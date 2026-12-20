from contextlib import ExitStack
from dataclasses import dataclass, field

import torch
import torch.cuda as tcd

import falkon
from falkon.mmv_ops.utils import _call_direct, _check_contiguity, _extract_flat, _get_gpu_info, _start_wait_processes
from falkon.options import BaseOptions
from falkon.utils.device_copy import copy
from falkon.utils.helpers import calc_gpu_block_sizes, select_dim_over_nm, sizeof_dtype
from falkon.utils.tensor_helpers import create_same_stride


@dataclass(frozen=True)
class ArgsFmm:
    X1: torch.Tensor
    X2: torch.Tensor
    out: torch.Tensor
    kernel: "falkon.kernels.Kernel"
    gpu_dtype: torch.dtype
    max_mem: float
    differentiable: bool
    num_streams: int = 1
    kwargs_m1: dict[str, torch.Tensor] = field(default_factory=dict)
    kwargs_m2: dict[str, torch.Tensor] = field(default_factory=dict)


def mm_run_starter(proc_idx, queue, device_id):
    a: ArgsFmm = queue.get()
    X1, X2, out = a.X1, a.X2, a.out
    kernel, computation_dtype = a.kernel, a.gpu_dtype
    differentiable = a.differentiable
    max_mem = a.max_mem
    # `dev` decides where computations are run (cuda or cpu)
    if device_id < 0:
        dev = torch.device("cpu")
    else:
        dev = torch.device(f"cuda:{device_id}")
    # decide ooc: if ooc, data and computation devices are different
    is_ooc = dev.type != X1.device.type
    change_dtype = computation_dtype != X1.dtype

    avail_mem = max_mem / sizeof_dtype(computation_dtype)
    extra_mem = kernel.extra_mem(is_differentiable=differentiable, dtype=X1.dtype)

    if differentiable:
        diff_coef_nm = 10
        n, m = select_dim_over_nm(
            max_n=X1.shape[0],
            max_m=X2.shape[0],
            d=X1.shape[1],
            coef_nd=extra_mem.get("nd", 0) + 1,
            coef_md=extra_mem.get("md", 0) + 1,
            coef_nm=(extra_mem.get("nm", 0) + 1) * diff_coef_nm,
            coef_n=extra_mem.get("n", 0),
            coef_m=extra_mem.get("m", 0),
            rest=extra_mem.get("d", 0),
            max_mem=avail_mem,
        )
    else:
        if is_ooc or change_dtype:
            # Need to allocate extra buffers for data-type change, or device change
            n, m = select_dim_over_nm(
                max_n=X1.shape[0],
                max_m=X2.shape[0],
                d=X1.shape[1],
                coef_nd=extra_mem.get("nd", 0) + 1,
                coef_md=extra_mem.get("md", 0) + 1,
                coef_nm=extra_mem.get("nm", 0) + 1,
                coef_n=extra_mem.get("n", 0),
                coef_m=extra_mem.get("m", 0),
                rest=extra_mem.get("d", 0),
                max_mem=avail_mem,
            )
        else:
            # No allocation will be performed by us. Only in-kernel stuff.
            n, m = select_dim_over_nm(
                max_n=X1.shape[0],
                max_m=X2.shape[0],
                d=X1.shape[1],
                coef_nd=extra_mem.get("nd", 0),
                coef_md=extra_mem.get("md", 0),
                coef_nm=extra_mem.get("nm", 0),
                coef_n=extra_mem.get("n", 0),
                coef_m=extra_mem.get("m", 0),
                rest=extra_mem.get("d", 0),
                max_mem=avail_mem,
            )

    # Run
    if differentiable:
        return mm_diff_run_thread(
            X1,
            X2,
            out,
            kernel,
            n,
            m,
            computation_dtype,
            dev,
            tid=proc_idx,
            kwargs_m1=a.kwargs_m1,
            kwargs_m2=a.kwargs_m2,
        )
    else:
        return mm_run_thread(
            X1,
            X2,
            out,
            kernel,
            n,
            m,
            computation_dtype,
            dev,
            tid=proc_idx,
            kwargs_m1=a.kwargs_m1,
            kwargs_m2=a.kwargs_m2,
        )


def mm_run_thread(
    m1: torch.Tensor,
    m2: torch.Tensor,
    out: torch.Tensor,
    kernel: "falkon.kernels.Kernel",
    n: int,
    m: int,
    comp_dt: torch.dtype,
    dev: torch.device,
    tid: int,
    kwargs_m1: dict[str, torch.Tensor],
    kwargs_m2: dict[str, torch.Tensor],
):
    is_ooc = dev.type != m1.device.type
    change_dtype = comp_dt != m1.dtype
    N, D = m1.shape
    M = m2.shape[0]

    """ Initialize extra buffers """
    flat_offset = 0
    total_memory = 0
    has_gpu_bufs = is_ooc or change_dtype
    if has_gpu_bufs:
        total_memory += n * m + n * D + m * D
    flat_dev_t = torch.empty(size=(total_memory,), dtype=comp_dt, device=dev)
    dev_nm, dev_m1, dev_m2 = None, None, None
    if has_gpu_bufs:
        dev_nm, flat_offset = _extract_flat(flat_dev_t, size=(n, m), other=out, offset=flat_offset)
        dev_m1, flat_offset = _extract_flat(flat_dev_t, size=(n, D), other=m1, offset=flat_offset)
        dev_m2, flat_offset = _extract_flat(flat_dev_t, size=(m, D), other=m2, offset=flat_offset)

    """ Run splitting along N, M """
    with ExitStack() as stack, torch.inference_mode():
        stream = None
        if dev.type == "cuda":
            stream = tcd.current_stream(dev) if tid == -1 else tcd.Stream(dev)
            stack.enter_context(tcd.device(dev))
            stack.enter_context(tcd.stream(stream))

        for i in range(0, N, n):
            leni = min(n, N - i)
            c_kwargs_m1 = {k: v[i:leni] for k, v in kwargs_m1.items()}

            if has_gpu_bufs:
                c_dev_m1 = copy(
                    m1[i : i + leni, :],
                    dev_m1[:leni, :],
                    non_blocking=True,
                    allow_dtype_change=True,
                )
            else:
                c_dev_m1 = m1[i : i + leni, :]

            for j in range(0, M, m):
                lenj = min(m, M - j)
                c_kwargs_m2 = {k: v[j:lenj] for k, v in kwargs_m2.items()}

                if has_gpu_bufs:
                    c_dev_m2 = copy(
                        m2[j : j + lenj, :],
                        dev_m2[:lenj, :],
                        non_blocking=True,
                        allow_dtype_change=True,
                    )
                    c_dev_out = dev_nm[:leni, :lenj]
                else:
                    c_dev_m2 = m2[j : j + lenj, :]
                    c_dev_out = out[i : i + leni, j : j + lenj]
                c_dev_out.fill_(0.0)

                # Compute kernel sub-matrix
                kernel.compute(
                    c_dev_m1,
                    c_dev_m2,
                    c_dev_out,
                    diag=False,
                    **c_kwargs_m1,
                    **c_kwargs_m2,
                )

                # Copy back to host
                if has_gpu_bufs:
                    copy(
                        c_dev_out,
                        out[i : i + leni, j : j + lenj],
                        non_blocking=True,
                        allow_dtype_change=True,
                    )
        if tid != -1 and stream is not None:
            stream.synchronize()
    return out


def mm_diff_run_thread(
    m1: torch.Tensor,
    m2: torch.Tensor,
    out: torch.Tensor,
    kernel: "falkon.kernels.DiffKernel",
    n: int,
    m: int,
    comp_dt: torch.dtype,
    dev: torch.device,
    tid: int,
    kwargs_m1: dict[str, torch.Tensor],
    kwargs_m2: dict[str, torch.Tensor],
):
    N, D = m1.shape
    M = m2.shape[0]

    """ Run splitting along N, M """
    bwd_out = torch.tensor(0.0, dtype=torch.float64, device=out.device)  # On data-dev
    with ExitStack() as stack:
        stream = None
        if dev.type == "cuda":
            stream = tcd.current_stream(dev) if tid == -1 else tcd.Stream(dev)
            stack.enter_context(tcd.device(dev))
            stack.enter_context(tcd.stream(stream))

        for i in range(0, N, n):
            leni = min(n, N - i)
            c_kwargs_m1 = {k: v[i:leni] for k, v in kwargs_m1.items()}

            c_dev_m1 = m1[i : i + leni, :].to(device=dev, dtype=comp_dt, non_blocking=True, copy=False)
            for j in range(0, M, m):
                lenj = min(m, M - j)
                c_kwargs_m2 = {k: v[j:lenj] for k, v in kwargs_m2.items()}

                c_dev_m2 = m2[j : j + lenj, :].to(device=dev, dtype=comp_dt, non_blocking=True, copy=False)
                c_dev_out = kernel.compute_diff(
                    c_dev_m1,
                    c_dev_m2,
                    diag=False,
                    **c_kwargs_m1,
                    **c_kwargs_m2,
                )
                c_out = c_dev_out.to(device=out.device, dtype=out.dtype, non_blocking=False, copy=False)
                bwd_out = bwd_out + c_out.mul(out[i : i + leni, j : j + lenj]).sum()
        if tid != -1 and stream is not None:
            stream.synchronize()
    return bwd_out


# noinspection PyMethodOverriding
class KernelMmFnFull(torch.autograd.Function):
    NUM_NON_DIFF_INPUTS = 6

    @staticmethod
    def run_cpu_cpu(
        X1,
        X2,
        out,
        kernel,
        dtype,
        options,
        diff,
        kwargs_m1: dict[str, torch.Tensor] | None,
        kwargs_m2: dict[str, torch.Tensor] | None,
    ):
        args = ArgsFmm(
            X1=X1,
            X2=X2,
            out=out,
            kernel=kernel,
            gpu_dtype=dtype,
            max_mem=options.max_cpu_mem,
            num_streams=1,
            differentiable=diff,
            kwargs_m1=kwargs_m1 or {},
            kwargs_m2=kwargs_m2 or {},
        )
        out = _call_direct(mm_run_starter, (args, -1))
        return out

    @staticmethod
    def run_cpu_gpu(
        X1,
        X2,
        out,
        kernel,
        dtype,
        options,
        diff,
        kwargs_m1: dict[str, torch.Tensor] | None,
        kwargs_m2: dict[str, torch.Tensor] | None,
    ):
        gpu_info = _get_gpu_info(options, slack=options.memory_slack)
        block_sizes = calc_gpu_block_sizes(gpu_info, X1.shape[0])
        args = []  # Arguments passed to each subprocess
        for i, g in enumerate(gpu_info):
            bwidth = block_sizes[i + 1] - block_sizes[i]
            if bwidth <= 0:
                continue
            X1_block = X1.narrow(0, block_sizes[i], bwidth)
            c_kwargs_m1 = {}
            if kwargs_m1 is not None:
                c_kwargs_m1 = {k: v[block_sizes[i] : block_sizes[i] + bwidth] for k, v in kwargs_m1.items()}
            args.append(
                (
                    ArgsFmm(
                        X1=X1_block,
                        X2=X2,
                        out=out.narrow(0, block_sizes[i], bwidth),
                        kernel=kernel,
                        gpu_dtype=dtype,
                        max_mem=g.usable_memory,
                        num_streams=options.num_fmm_streams,
                        differentiable=diff,
                        kwargs_m1=c_kwargs_m1,
                        kwargs_m2=kwargs_m2 or {},
                    ),
                    g.Id,
                )
            )
        call_outputs = _start_wait_processes(mm_run_starter, args)
        if not diff:
            return out
        return call_outputs

    @staticmethod
    def run_gpu_gpu(
        X1,
        X2,
        out,
        kernel,
        dtype,
        options,
        diff,
        kwargs_m1: dict[str, torch.Tensor] | None,
        kwargs_m2: dict[str, torch.Tensor] | None,
    ):
        data_dev = X1.device
        gpu_info = _get_gpu_info(options, slack=options.memory_slack)
        single_gpu_info = [g for g in gpu_info if g.Id == data_dev.index][0]
        args = ArgsFmm(
            X1=X1,
            X2=X2,
            out=out,
            kernel=kernel,
            gpu_dtype=dtype,
            max_mem=single_gpu_info.usable_memory,
            num_streams=options.num_fmm_streams,
            differentiable=diff,
            kwargs_m1=kwargs_m1 or {},
            kwargs_m2=kwargs_m2 or {},
        )
        return _call_direct(mm_run_starter, (args, data_dev.index))

    @staticmethod
    def run_diag(
        X1,
        X2,
        out,
        kernel: "falkon.kernels.Kernel",
        diff: bool,
        kwargs_m1: dict[str, torch.Tensor] | None,
        kwargs_m2: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        kwargs_m1 = kwargs_m1 or {}
        kwargs_m2 = kwargs_m2 or {}
        if diff:
            out_ = kernel.compute_diff(X1, X2, diag=True, **kwargs_m1, **kwargs_m2)
            if not out_.requires_grad:
                out_.requires_grad_()
            return out_.dot(out)
        else:
            return kernel.compute(X1, X2, out, diag=True, **kwargs_m1, **kwargs_m2)

    @staticmethod
    def forward(
        ctx,
        kernel: "falkon.kernels.Kernel",
        opt: BaseOptions | None,
        kwargs_m1: dict[str, torch.Tensor] | None,
        kwargs_m2: dict[str, torch.Tensor] | None,
        out: torch.Tensor | None,
        diag: bool,
        X1: torch.Tensor,
        X2: torch.Tensor,
        *kernel_params,
    ):
        opt = opt if opt else BaseOptions()
        _check_contiguity((X1, "X1"), (X2, "X2"), (out, "out"))
        differentiable = isinstance(kernel, falkon.kernels.DiffKernel) and any(
            t.requires_grad for t in [X1, X2] + [*kernel_params]
        )

        N = X1.shape[0]
        M = X2.shape[0]
        data_dev = X1.device
        comp_dev_type = "cpu" if opt.use_cpu or not torch.cuda.is_available() else "cuda"
        if out is None:
            out_size = (N,) if diag else (N, M)
            out = create_same_stride(
                out_size,
                X1,
                X1.dtype,
                device=data_dev,
                pin_memory=data_dev.type != "cuda" and comp_dev_type == "cuda",
            )
        # If float32 we need to upcast to float64 to avoid numerical precision errors in the kernel
        comp_dtype = X1.dtype
        if sizeof_dtype(comp_dtype) < 8 and opt.no_single_kernel:
            comp_dtype = torch.float64

        with torch.inference_mode():
            if diag:
                out = KernelMmFnFull.run_diag(X1, X2, out, kernel, False, kwargs_m1, kwargs_m2)
            elif comp_dev_type == "cpu" and data_dev.type == "cpu":
                out = KernelMmFnFull.run_cpu_cpu(X1, X2, out, kernel, comp_dtype, opt, False, kwargs_m1, kwargs_m2)
            elif comp_dev_type == "cuda" and data_dev.type == "cuda":
                out = KernelMmFnFull.run_gpu_gpu(X1, X2, out, kernel, comp_dtype, opt, False, kwargs_m1, kwargs_m2)
            elif comp_dev_type == "cuda" and data_dev.type == "cpu":
                out = KernelMmFnFull.run_cpu_gpu(X1, X2, out, kernel, comp_dtype, opt, False, kwargs_m1, kwargs_m2)
            else:
                raise RuntimeError("Requested CPU computations with CUDA data. This should not happen.")

        if not differentiable:
            ctx.mark_non_differentiable(out)
        else:
            ctx.save_for_backward(X1, X2, *kernel_params)
            ctx.kernel = kernel
            ctx.opt = opt
            ctx.comp_dtype = comp_dtype
            ctx.diag = diag
            ctx.kwargs_m1 = kwargs_m1
            ctx.kwargs_m2 = kwargs_m2
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, outputs):
        X1, X2, *kernel_params = ctx.saved_tensors

        data_dev = X1.device
        comp_dev_type = "cpu" if ctx.opt.use_cpu or not torch.cuda.is_available() else "cuda"

        # We must rerun MM in differentiable mode this time.
        with torch.autograd.enable_grad():
            if ctx.diag:
                out = KernelMmFnFull.run_diag(X1, X2, outputs, ctx.kernel, True, ctx.kwargs_m1, ctx.kwargs_m2)
            elif comp_dev_type == "cpu" and data_dev.type == "cpu":
                out = KernelMmFnFull.run_cpu_cpu(
                    X1, X2, outputs, ctx.kernel, ctx.comp_dtype, ctx.opt, True, ctx.kwargs_m1, ctx.kwargs_m2
                )
            elif comp_dev_type == "cuda" and data_dev.type == "cuda":
                out = KernelMmFnFull.run_gpu_gpu(
                    X1, X2, outputs, ctx.kernel, ctx.comp_dtype, ctx.opt, True, ctx.kwargs_m1, ctx.kwargs_m2
                )
            elif comp_dev_type == "cuda" and data_dev.type == "cpu":
                out = KernelMmFnFull.run_cpu_gpu(
                    X1, X2, outputs, ctx.kernel, ctx.comp_dtype, ctx.opt, True, ctx.kwargs_m1, ctx.kwargs_m2
                )
            else:
                raise RuntimeError("Requested CPU computations with CUDA data. This should not happen.")
            if isinstance(out, (tuple, list)):
                bwd = sum(out)
            else:
                bwd = out

        saved_idx = 0
        needs_grad = []
        for i, i_grad in enumerate(ctx.needs_input_grad):
            if i_grad:
                needs_grad.append(ctx.saved_tensors[saved_idx])
            if i >= KernelMmFnFull.NUM_NON_DIFF_INPUTS:
                saved_idx += 1
        grads = torch.autograd.grad(bwd, needs_grad, retain_graph=False, allow_unused=True)
        grads_idx = 0
        results = []
        for _, i_grad in enumerate(ctx.needs_input_grad):
            if i_grad:
                results.append(grads[grads_idx])
                grads_idx += 1
            else:
                results.append(None)
        return tuple(results)


def fmm(
    kernel: "falkon.kernels.Kernel",
    opt: BaseOptions | None,
    out: torch.Tensor | None,
    diag: bool,
    X1: torch.Tensor,
    X2: torch.Tensor,
    kwargs_m1: dict[str, torch.Tensor] | None = None,
    kwargs_m2: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    import falkon.kernels

    if isinstance(kernel, falkon.kernels.DiffKernel):
        return KernelMmFnFull.apply(kernel, opt, kwargs_m1, kwargs_m2, out, diag, X1, X2, *kernel.diff_params.values())
    else:
        return KernelMmFnFull.apply(kernel, opt, kwargs_m1, kwargs_m2, out, diag, X1, X2)
