"""Benchmark for the parallel LAUUM (``falkon.ooc_ops.ooc_lauum.gpu_lauum``).

Computes ``L^T L`` for the lower triangle ``L`` of the input, as ``gpu_lauum(..., upper=False)`` does. It is meant to
answer two questions:

1. Are the block sizes sensible? Today the runner derives a memory cap from the free GPU memory, and
   ``calc_block_sizes3`` then splits the matrix into blocks of about 7000 rows (5000 in F order: the preferred
   size), below that cap. ``--block-size`` overrides the preferred size (the memory cap still applies) and ``auto``
   keeps the runner's choice. Every row prints the memory cap and the block sizes actually used.
2. Is the in-core path worth having, and is the out-of-core path the right choice when the matrix would fit on one
   GPU? Modes:
     incore   the matrix lives on GPU 0 (the runner then uses that GPU only)
     staged   the matrix lives in pinned host memory: copy it to GPU 0, run in-core, copy it back (timed together).
              This is what ``gpu_lauum`` could do for a host matrix that fits on one GPU.
     pinned   the matrix lives in pinned host memory and the out-of-core path runs on ``--gpus`` GPUs
     ref-mm   in-core reference: ``tril(A).T @ tril(A)`` with a plain cuBLAS GEMM (6x the flops of LAUUM, needs
              room for two more matrices). How close the blocked algorithm gets to "just call cuBLAS".
     kernel   in-core, the whole matrix in a single call of the custom kernel ``falkon.c_ext.lauum_cuda`` (the one
              the blocked algorithm uses on diagonal blocks), into a second n x n buffer which is then written back
              into the output triangle. The time includes the write-back; the kernel alone is printed separately.
              The kernel indexes with 32-bit ints, so it only runs while n^2 < 2^31 (n <= 46340).

TFLOP/s are effective: ``n^3 / 3`` (the flops of LAUUM) over the time. Before each problem the script also measures,
on GPU 0 and for every block size of the sweep, the speed of a square GEMM and of the custom diagonal-block kernel
(``falkon.c_ext.lauum_cuda``), which together bound what the blocked algorithm can achieve.

Every configuration is checked after its last repetition (unless ``--no-check``): the residual
``|S v - L^T L v| / |L^T L v|`` on random probes, where ``S`` is the symmetric matrix the output triangle holds, and
the other strict triangle must be unchanged.

Profile mode (``--profile DIR``) runs a single configuration and writes a profiler trace (open it in
https://ui.perfetto.dev), then prints peak memory, how the time of each GPU splits between the kernels (LAUUM,
SYRK, TRMM, GEMM, other) and copies, and the most expensive operations.

Examples
--------
    # block size sweep, all modes, 1 GPU
    python falkon/tests/benchmark_ooc_lauum.py --n 10000 20000 40000 --gpus 1
    # out-of-core on 1 and 2 GPUs, a few block sizes, with and without double buffering
    python falkon/tests/benchmark_ooc_lauum.py --n 60000 --modes pinned --gpus 1 2 --block-size auto 4096 10000 \\
        --double-buffer on off
    # profile one configuration
    python falkon/tests/benchmark_ooc_lauum.py --profile prof/ --n 40000 --modes pinned --order C --block-size auto
"""

import argparse
import collections
import contextlib
import functools
import itertools
import json
import math
import os
import statistics
import time
import traceback
from unittest import mock

import torch

import falkon.ooc_ops.ooc_lauum as ooc_lauum
from falkon.options import FalkonOptions
from falkon.ooc_ops.ooc_utils import calc_block_sizes
from falkon.utils.tensor_helpers import create_fortran

DTYPES = {"float32": torch.float32, "float64": torch.float64}
RESID_TOL = {"float32": 1e-4, "float64": 1e-10}
MODES = ("incore", "staged", "pinned", "ref-mm", "kernel")
SINGLE_GPU_MODES = ("incore", "staged", "ref-mm", "kernel")
GPU_RESIDENT_MODES = ("incore", "ref-mm", "kernel")  # the matrix lives on GPU 0
NO_BLOCKS_MODES = ("ref-mm", "kernel")  # no block size to sweep
KERNEL_MAX_N = 46340  # lauum_cuda computes offsets in int32


# ---------------------------------------------------------------------------------------------------------------
# Matrices and checks
# ---------------------------------------------------------------------------------------------------------------


def alloc(n: int, dtype: torch.dtype, order: str, device: str) -> torch.Tensor:
    pin = device == "cpu"
    if order == "F":
        return create_fortran((n, n), dtype=dtype, device=device, pin_memory=pin)
    return torch.empty((n, n), dtype=dtype, device=device, pin_memory=pin)


def fill(A: torch.Tensor, seed: int) -> None:
    """Values in [0, 1), built from two random vectors so that filling a large matrix is a fast elementwise op.
    LAUUM timings do not depend on the values."""
    g = torch.Generator(device=A.device).manual_seed(seed)
    n = A.shape[0]
    r = torch.rand(n, 1, generator=g, dtype=A.dtype, device=A.device)
    c = torch.rand(1, n, generator=g, dtype=A.dtype, device=A.device)
    torch.add(r, c, out=A)
    A.frac_()


def _tril_panels(M: torch.Tensor, k: int, chunk: int):
    """Panels of ``tril(M, k)`` in float64, taken along M's contiguous direction: (row slice, col slice, block)."""
    n = M.shape[0]
    if M.stride(0) == 1:  # column-major: column panels are contiguous
        for j0 in range(0, n, chunk):
            j1 = min(j0 + chunk, n)
            yield slice(0, n), slice(j0, j1), torch.tril(M[:, j0:j1].double(), k - j0)
    else:  # row-major: row panels
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            yield slice(i0, i1), slice(0, n), torch.tril(M[i0:i1].double(), k + i0)


def tril_mv(M, V, k, chunk):
    """tril(M, k) @ V"""
    out = torch.zeros_like(V)
    for rs, cs, B in _tril_panels(M, k, chunk):
        out[rs] += B @ V[cs]
    return out


def tril_tmv(M, V, k, chunk):
    """tril(M, k).T @ V"""
    out = torch.zeros_like(V)
    for rs, cs, B in _tril_panels(M, k, chunk):
        out[cs] += B.T @ V[rs]
    return out


def tril_sum(M, k, chunk):
    return sum(B.sum().item() for *_, B in _tril_panels(M, k, chunk))


class Checker:
    """Probes computed from the freshly filled input; ``check`` compares them with the output of one run.

    With ``write_opposite`` the result goes to the upper triangle (diagonal included) and the strict lower triangle
    must be unchanged; otherwise the result overwrites the lower triangle and the strict upper one must be unchanged.
    """

    def __init__(self, A, write_opposite, probes, chunk, seed):
        self.write_opposite, self.chunk = write_opposite, chunk
        self.V = torch.randn(A.shape[0], probes, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        self.V = self.V.to(A.device)
        self.expected = tril_tmv(A, tril_mv(A, self.V, 0, chunk), 0, chunk)  # L^T (L V)
        self.guard0 = self._guard(A)

    def _guard(self, A):
        # Strict triangle that must not change: lower of A (write_opposite) or upper of A == lower of A.T.
        return tril_sum(A if self.write_opposite else A.T, -1, self.chunk)

    def check(self, A):
        V, c = self.V, self.chunk
        if self.write_opposite:  # S = triu(A) + triu(A, 1).T
            SV = tril_tmv(A.T, V, 0, c) + tril_mv(A.T, V, -1, c)
        else:  # S = tril(A) + tril(A, -1).T
            SV = tril_mv(A, V, 0, c) + tril_tmv(A, V, -1, c)
        resid = ((SV - self.expected).norm() / self.expected.norm()).item()
        guard = self._guard(A)
        return resid, abs(guard - self.guard0) <= 1e-10 * max(abs(self.guard0), 1.0)


# ---------------------------------------------------------------------------------------------------------------
# Running the LAUUM
# ---------------------------------------------------------------------------------------------------------------


DOUBLE_BUFFER = {"auto": None, "on": True, "off": False}


@contextlib.contextmanager
def lauum_overrides(num_gpus: int, block_size, double_buffer: str, record: dict):
    """Run ``gpu_lauum`` on the first ``num_gpus`` GPUs, with the given block size and double buffering, and record
    the memory cap, the blocks and the double buffering it used.

    Block size ``auto`` keeps ``calc_block_sizes3`` (blocks of about 7000, 5000 in F order, below the memory cap); an
    integer splits the matrix evenly into blocks of at most that size, still below the memory cap, with a multiple of
    the GPU count.
    Double buffering ``on`` / ``off`` overrides ``gpu_lauum``'s choice, after it has chosen the blocks: forcing it
    ``on`` when ``gpu_lauum`` would not use it may exceed the memory available.
    """
    orig_block_sizes = ooc_lauum.calc_block_sizes3
    orig_par_lauum = ooc_lauum.par_lauum_lower
    orig_device_info = ooc_lauum.devices.get_device_info

    def block_sizes(max_block_size, num_devices, num_rows, **kwargs):
        if block_size == "auto":
            bs = orig_block_sizes(max_block_size, num_devices, num_rows, **kwargs)
        else:
            bs = calc_block_sizes(min(block_size, max_block_size), num_devices, num_rows, 1)
        record.update(max_block_size=max_block_size, block_sizes=bs)
        return bs

    def par_lauum(*args, **kwargs):
        if double_buffer != "auto":
            kwargs["double_buffer"] = DOUBLE_BUFFER[double_buffer]
        record["double_buffer_used"] = kwargs.get("double_buffer")
        return orig_par_lauum(*args, **kwargs)

    def device_info(opt):
        return {k: v for k, v in orig_device_info(opt).items() if k < num_gpus}

    with (
        mock.patch.object(ooc_lauum, "calc_block_sizes3", block_sizes),
        mock.patch.object(ooc_lauum, "par_lauum_lower", par_lauum),
        mock.patch.object(ooc_lauum.devices, "get_device_info", device_info),
    ):
        yield


def make_runner(mode, num_gpus, block_size, write_opposite, max_gpu_mem, record, double_buffer="auto"):
    """A function of the input matrix running one LAUUM in the given mode."""
    opt = FalkonOptions(use_cpu=False, compute_arch_speed=False, max_gpu_mem=max_gpu_mem)

    def run_lauum(A):
        with lauum_overrides(num_gpus, block_size, double_buffer, record):
            ooc_lauum.gpu_lauum(A, upper=False, overwrite=True, write_opposite=write_opposite, opt=opt)

    if mode in ("incore", "pinned"):
        return run_lauum
    if mode == "staged":

        def staged(A):
            A_gpu = torch.empty_strided(A.shape, A.stride(), dtype=A.dtype, device="cuda:0")
            A_gpu.copy_(A, non_blocking=True)
            run_lauum(A_gpu)
            A.copy_(A_gpu)  # blocking: A is usable on return
            del A_gpu

        return staged
    if mode == "ref-mm":

        def ref_mm(A):
            L = torch.tril(A)
            torch.mm(L.T, L)

        return ref_mm
    if mode == "kernel":
        return functools.partial(run_kernel, write_opposite=write_opposite, record=record)
    raise ValueError(mode)


def run_kernel(A, write_opposite, record, chunk=4096):
    """LAUUM of the whole matrix with one ``lauum_cuda`` call, then the result is written into A's output triangle.

    The kernel reads one triangle of its input and writes the same triangle of a different output (in place would
    race), with column-major indexing. A C-contiguous A is the column-major A.T, whose upper triangle holds L^T:
    the upper kernel computes L^T (L^T)^T = L^T L as well.
    """
    from falkon.c_ext import lauum_cuda

    n = A.shape[0]
    out = create_fortran((n, n), A.dtype, A.device)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    if A.stride(0) == 1:  # F-contiguous: lower kernel, result in the lower triangle of out
        lauum_cuda(n=n, A=A, lda=A.stride(1), B=out, ldb=n, lower=True)
        res_lower = out
    else:  # C-contiguous: upper kernel on A.T, result in the upper triangle of out
        lauum_cuda(n=n, A=A.T, lda=A.stride(0), B=out, ldb=n, lower=False)
        res_lower = out.T  # the result is symmetric
    end.record()

    # Write-back, by column panels: upper triangle of A <- res_lower.T (write_opposite), or lower <- res_lower.
    src = res_lower.T if write_opposite else res_lower
    rows = torch.arange(n, device=A.device)[:, None]
    for j0 in range(0, n, chunk):
        j1 = min(j0 + chunk, n)
        cols = torch.arange(j0, j1, device=A.device)[None, :]
        mask = rows <= cols if write_opposite else rows >= cols
        panel = A[:, j0:j1]
        panel.copy_(torch.where(mask, src[:, j0:j1], panel))
    end.synchronize()
    record.setdefault("kernel_times", []).append(start.elapsed_time(end) / 1e3)
    record["kernel_time"] = min(record["kernel_times"])


def sync_all():
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def measure(args, A, fn, checker, row):
    try:
        times = []
        for _ in range(args.reps):
            fill(A, args.seed)
            torch.cuda.empty_cache()  # the memory cap the runner computes depends on what the allocator holds
            sync_all()
            t0 = time.perf_counter()
            fn(A)
            sync_all()
            times.append(time.perf_counter() - t0)
        best = min(times)
        row.update(times=times, best=best, median=statistics.median(times), tflops=row["n"] ** 3 / 3 / best / 1e12)
        if checker is not None and row["mode"] != "ref-mm":
            resid, guard_ok = checker.check(A)
            row.update(resid=resid, guard_ok=guard_ok)
    except Exception as e:  # noqa: BLE001 -- keep sweeping, record what failed
        row["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    torch.cuda.empty_cache()
    return row


def print_row(row):
    if "error" in row:
        status = f"ERROR {row['error'][:120]}"
    else:
        status = f"best {row['best']:8.3f}s  median {row['median']:8.3f}s  {row['tflops']:6.2f} TFLOP/s"
        if "resid" in row:
            ok = row["resid"] < RESID_TOL[row["dtype"]] and row["guard_ok"]
            status += f"  resid {row['resid']:.1e}{'' if ok else '  << CHECK FAILED'}"
    if "kernel_time" in row:
        status += f"  (lauum_cuda alone {row['kernel_time']:.3f}s, {row['n'] ** 3 / 3 / row['kernel_time'] / 1e12:.2f} TFLOP/s)"
    blocks = row.get("block_sizes")
    bdesc = f"k={len(blocks):3d} bs={max(blocks):6d} cap={row['max_block_size']:7d}" if blocks else " " * 26
    if row.get("double_buffer_used") is not None:
        bdesc += f" buffers={2 if row['double_buffer_used'] else 1}({row['double_buffer']})"
    print(
        f"n={row['n']:6d} {row['dtype']} {row['order']} {row['mode']:7s} gpus={row['gpus']} "
        f"req={str(row['block_size']):>5s} {bdesc}  {status}",
        flush=True,
    )


# ---------------------------------------------------------------------------------------------------------------
# Kernel speeds
# ---------------------------------------------------------------------------------------------------------------


def _time_cuda(fn, reps=5):
    fn()  # warm-up
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return min(times)


def kernel_speeds(dtype, sizes, results):
    """GEMM and diagonal-block LAUUM kernel speed on GPU 0 for each block size."""
    from falkon.c_ext import lauum_cuda

    for b in sorted(set(sizes)):
        try:
            X = create_fortran((b, b), dtype, "cuda:0").uniform_()
            Y = create_fortran((b, b), dtype, "cuda:0")
            Z = create_fortran((b, b), dtype, "cuda:0")
            t_gemm = _time_cuda(lambda: torch.mm(X, Y, out=Z))
            t_lauum = _time_cuda(lambda: lauum_cuda(n=b, A=X, lda=b, B=Y, ldb=b, lower=True))
            row = dict(
                kind="kernel",
                dtype=str(dtype).split(".")[-1],
                b=b,
                gemm_tflops=2 * b**3 / t_gemm / 1e12,
                lauum_tflops=b**3 / 3 / t_lauum / 1e12,
                lauum_time=t_lauum,
            )
            results.append(row)
            print(
                f"  b={b:6d}: GEMM {row['gemm_tflops']:6.2f} TFLOP/s | lauum_cuda {row['lauum_tflops']:6.2f} "
                f"TFLOP/s ({t_lauum * 1e3:8.2f}ms per diagonal block, "
                f"{row['gemm_tflops'] / row['lauum_tflops']:5.1f}x slower per flop than GEMM)",
                flush=True,
            )
            del X, Y, Z
        except Exception as e:  # noqa: BLE001
            print(f"  b={b}: ERROR {type(e).__name__}: {e}")
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------------------------


def fits_on_gpu(n, dtype, copies, max_gpu_mem):
    free = min(torch.cuda.mem_get_info(0)[0], max_gpu_mem)
    return copies * n * n * dtype.itemsize < free - 1 * 2**30


def run_problem(args, n, dtype_name, order, results):
    dtype = DTYPES[dtype_name]
    max_gpu_mem = args.max_gpu_mem_gb * 2**30
    block_sizes = [b for b in args.block_size if b == "auto" or b <= n]
    print(f"\n=== n={n} {dtype_name} order={order} ({n * n * dtype.itemsize / 2**30:.1f}GB) ===", flush=True)

    def configs(mode):
        if mode in NO_BLOCKS_MODES:
            return [(1, "-", "auto")]
        gpus = [1] if mode in SINGLE_GPU_MODES else args.gpus
        double_buffer = args.double_buffer if mode == "pinned" else ["auto"]  # in core it has no effect
        return list(itertools.product(gpus, block_sizes, double_buffer))

    for mode in args.modes:
        if mode == "kernel" and n > KERNEL_MAX_N:
            print(f"kernel: skipped, lauum_cuda overflows its int32 indices for n > {KERNEL_MAX_N}")
            continue
        on_gpu = mode in GPU_RESIDENT_MODES
        copies = {"incore": 1, "staged": 1, "ref-mm": 3, "kernel": 2}.get(mode, 0)
        if copies and not fits_on_gpu(n, dtype, copies, max_gpu_mem):
            print(f"{mode}: skipped, {copies} copies of the matrix do not fit on GPU 0")
            continue
        A = alloc(n, dtype, order, "cuda:0" if on_gpu else "cpu")
        fill(A, args.seed)
        checker = None
        if not args.no_check and mode != "ref-mm":
            checker = Checker(A, args.write_opposite, args.probes, args.chunk, args.seed + 1)
        for G, bs, db in configs(mode):
            record = {}
            fn = make_runner(mode, G, bs, args.write_opposite, max_gpu_mem, record, db)
            row = dict(
                kind="run", n=n, dtype=dtype_name, order=order, mode=mode, gpus=G, block_size=bs, double_buffer=db
            )
            measure(args, A, fn, checker, row)
            row.update(record)
            results.append(row)
            print_row(row)
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)
        del A, checker
        torch.cuda.empty_cache()


def print_summary(results):
    print("\n=== Summary: best block size per mode, and the runner's own choice (auto) ===")
    runs = [r for r in results if r.get("kind") == "run" and "error" not in r]
    for key in sorted({(r["n"], r["dtype"], r["order"]) for r in runs}):
        rows = [r for r in runs if (r["n"], r["dtype"], r["order"]) == key]
        print(f"n={key[0]} {key[1]} order={key[2]}:")
        best_by_mode = {}
        for mode, G in sorted({(r["mode"], r["gpus"]) for r in rows}):
            mrows = [r for r in rows if r["mode"] == mode and r["gpus"] == G]
            best = min(mrows, key=lambda r: r["best"])
            best_by_mode[mode, G] = best
            line = f"  {mode:7s} gpus={G}: best {best['best']:8.3f}s ({best['tflops']:6.2f} TFLOP/s)"
            if "block_sizes" in best:
                line += f" with k={len(best['block_sizes'])} bs={max(best['block_sizes'])}"
            if best.get("double_buffer_used") is not None:
                line += f" buffers={2 if best['double_buffer_used'] else 1}"
            auto = [r for r in mrows if r["block_size"] == "auto" and r["double_buffer"] == "auto"]
            if auto and auto[0] is not best:
                a = auto[0]
                line += (
                    f" | auto {a['best']:8.3f}s, bs={max(a['block_sizes'])} ({a['best'] / best['best']:.2f}x the best)"
                )
            print(line)
        pinned1 = best_by_mode.get(("pinned", 1))
        for other in ("staged", "incore"):
            o = best_by_mode.get((other, 1))
            if pinned1 and o:
                print(f"  pinned (1 GPU) / {other}: {pinned1['best'] / o['best']:.2f}x")
        incore, kernel = best_by_mode.get(("incore", 1)), best_by_mode.get(("kernel", 1))
        if incore and kernel:
            print(
                f"  kernel / incore (blocked): {kernel['best'] / incore['best']:.2f}x with write-back, "
                f"{kernel['kernel_time'] / incore['best']:.2f}x the kernel alone"
            )


# ---------------------------------------------------------------------------------------------------------------
# Profile mode
# ---------------------------------------------------------------------------------------------------------------


def _union_length(intervals):
    total, cur_start, cur_end = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_end is None or s > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    return total + (cur_end - cur_start if cur_end is not None else 0.0)


def _category(e):
    name = e["name"].lower()
    if e["cat"] == "gpu_memcpy":
        return "h2d" if "htod" in name else "d2h" if "dtoh" in name else "d2d"
    if e["cat"] == "gpu_memset":
        return "other kernels"
    for key in ("lauum", "syrk", "trmm"):
        if key in name:
            return key
    if "gemm" in name or "xmma" in name or "cutlass" in name:
        return "gemm"
    return "other kernels"


CATEGORIES = ("lauum", "syrk", "trmm", "gemm", "other kernels", "h2d", "d2h", "d2d")


def print_trace_summary(trace_path: str) -> None:
    """Per GPU: share of the span spent in each kind of kernel and copy, and how much of it nothing ran.

    Kernels are classified by name. cuBLAS may implement SYRK/TRMM with kernels whose names say ``gemm``: check the
    kernel table printed below when the split looks odd. Categories can overlap in time (different streams).
    """
    with open(trace_path) as fh:
        events = json.load(fh)["traceEvents"]
    gpu_events = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu_events:
        print("No GPU activity found in the trace.")
        return
    t0 = min(e["ts"] for e in gpu_events)
    span = max(e["ts"] + e["dur"] for e in gpu_events) - t0
    busy = collections.defaultdict(lambda: collections.defaultdict(list))
    nbytes = collections.defaultdict(float)
    for e in gpu_events:
        device = e.get("args", {}).get("device", e.get("pid"))
        cat = _category(e)
        busy[device][cat].append((e["ts"], e["ts"] + e["dur"]))
        nbytes[device, cat] += e.get("args", {}).get("bytes", 0)
    print(f"GPU activity over {span / 1e6:.3f}s (first to last GPU operation, all GPUs):")
    for device in sorted(busy, key=str):
        parts = []
        for cat in CATEGORIES:
            if not busy[device][cat]:
                continue
            t = _union_length(busy[device][cat])
            part = f"{cat} {100 * t / span:5.1f}%"
            if cat in ("h2d", "d2h", "d2d"):
                gb = nbytes[device, cat] / 2**30
                part += f" ({gb:.1f}GB, {gb / (t / 1e6):.1f}GB/s)"
            parts.append(part)
        compute = _union_length(
            [iv for cat in ("lauum", "syrk", "trmm", "gemm", "other kernels") for iv in busy[device][cat]]
        )
        idle = span - _union_length([iv for ivs in busy[device].values() for iv in ivs])
        parts.append(f"any kernel {100 * compute / span:5.1f}%")
        parts.append(f"nothing running {100 * idle / span:5.1f}%")
        print(f"  GPU {device}: " + " | ".join(parts))


def profile_run(args):
    from torch.profiler import ProfilerActivity, profile

    n, dtype_name, order, mode, G, bs, db = (
        args.n[0],
        args.dtype[0],
        args.order[0],
        args.modes[0],
        args.gpus[0],
        args.block_size[0],
        args.double_buffer[0],
    )
    if mode in SINGLE_GPU_MODES:
        G = 1
    dtype = DTYPES[dtype_name]
    max_gpu_mem = args.max_gpu_mem_gb * 2**30
    os.makedirs(args.profile, exist_ok=True)
    if mode == "kernel" and n > KERNEL_MAX_N:
        raise SystemExit(f"lauum_cuda overflows its int32 indices for n > {KERNEL_MAX_N}")
    A = alloc(n, dtype, order, "cuda:0" if mode in GPU_RESIDENT_MODES else "cpu")
    fill(A, args.seed)
    checker = (
        None
        if args.no_check or mode == "ref-mm"
        else Checker(A, args.write_opposite, args.probes, args.chunk, args.seed + 1)
    )
    record = {}
    fn = make_runner(mode, G, bs, args.write_opposite, max_gpu_mem, record, db)

    def timed():
        fill(A, args.seed)
        torch.cuda.empty_cache()
        sync_all()
        t0 = time.perf_counter()
        fn(A)
        sync_all()
        return time.perf_counter() - t0

    timed()  # warm-up: CUDA contexts, cuBLAS handles, allocator pools
    elapsed = timed()
    fill(A, args.seed)
    torch.cuda.empty_cache()
    sync_all()
    for d in range(G):
        torch.cuda.reset_peak_memory_stats(d)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        fn(A)
        sync_all()
        elapsed_prof = time.perf_counter() - t0
    stem = os.path.join(args.profile, f"lauum_n{n}_{dtype_name}_{order}_{mode}_{G}gpu_bs{bs}_db{db}")
    prof.export_chrome_trace(f"{stem}_trace.json")

    blocks = record.get("block_sizes")
    print(f"n={n} {dtype_name} order={order} mode={mode} gpus={G} block size requested={bs} double buffer={db}")
    if blocks:
        print(f"memory cap on the block size {record['max_block_size']}, blocks used ({len(blocks)}): {blocks}")
    if record.get("double_buffer_used") is not None:
        print(f"column buffers per GPU: {2 if record['double_buffer_used'] else 1} each for columns b and r")
    print(
        f"{elapsed:.3f}s ({n**3 / 3 / elapsed / 1e12:.2f} TFLOP/s), {elapsed_prof:.3f}s under the profiler",
        end="",
    )
    if checker is not None:
        resid, guard_ok = checker.check(A)
        print(f"; residual {resid:.1e}, other triangle {'unchanged' if guard_ok else 'MODIFIED'}")
    else:
        print()
    for d in range(G):
        print(
            f"GPU {d}: peak allocated {torch.cuda.max_memory_allocated(d) / 2**30:.2f}GB, "
            f"peak reserved {torch.cuda.max_memory_reserved(d) / 2**30:.2f}GB"
        )
    print_trace_summary(f"{stem}_trace.json")
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
    print(f"Trace: {stem}_trace.json (https://ui.perfetto.dev)")


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------


def block_size_arg(value: str):
    return value if value == "auto" else int(value)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[10_000, 20_000, 40_000], help="matrix sizes")
    p.add_argument("--dtype", nargs="+", choices=list(DTYPES), default=["float32"])
    p.add_argument("--order", nargs="+", choices=["C", "F"], default=["C", "F"])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--gpus", type=int, nargs="+", default=[1], help="GPU counts for the pinned (out-of-core) mode")
    p.add_argument(
        "--block-size",
        type=block_size_arg,
        nargs="+",
        default=["auto", 2048, 4096, 7000, 10000, 14000, 20000],
        help="preferred block sizes, or 'auto' for the runner's choice; sizes above n are skipped",
    )
    p.add_argument(
        "--double-buffer",
        nargs="+",
        choices=list(DOUBLE_BUFFER),
        default=["auto"],
        help="pinned mode: two GPU buffers per column so loads overlap computation; auto: gpu_lauum's choice. "
        "on/off override it after the blocks are chosen (forcing 'on' may exceed the memory available)",
    )
    p.add_argument(
        "--no-write-opposite",
        dest="write_opposite",
        action="store_false",
        help="overwrite the input triangle instead of writing to the opposite one (gpu_lauum's callers use the latter)",
    )
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--max-gpu-mem-gb", type=float, default=math.inf, help="cap on the GPU memory the runner may use")
    p.add_argument("--no-check", action="store_true", help="skip the correctness check")
    p.add_argument("--no-kernels", action="store_true", help="skip the GEMM / lauum_cuda kernel speeds")
    p.add_argument("--probes", type=int, default=4, help="random vectors for the residual check")
    p.add_argument("--chunk", type=int, default=1024, help="panel width for the checks")
    p.add_argument("--profile", metavar="DIR", default=None, help="profile a single configuration, traces in DIR")
    p.add_argument("--out", default="benchmark_ooc_lauum.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.cuda.init()
    if max(args.gpus) > torch.cuda.device_count():
        p.error(f"Asked for {max(args.gpus)} GPUs, found {torch.cuda.device_count()}.")

    if args.profile:
        multi = [
            k
            for k in ("n", "dtype", "order", "modes", "gpus", "block_size", "double_buffer")
            if len(getattr(args, k)) > 1
        ]
        if multi:
            p.error(f"--profile runs a single configuration: give one value for {', '.join(multi)}.")
        profile_run(args)
        return

    results = []
    if not args.no_kernels:
        sizes = [b for b in args.block_size if b != "auto"] + [7000]
        for dtype_name in args.dtype:
            print(f"\n=== Kernel speeds on GPU 0, {dtype_name} ===")
            kernel_speeds(DTYPES[dtype_name], sizes, results)
    for n, dtype_name, order in itertools.product(args.n, args.dtype, args.order):
        run_problem(args, n, dtype_name, order, results)
    print_summary(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
