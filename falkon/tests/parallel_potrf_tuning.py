"""Performance tuning for the PyTorch multi-GPU Cholesky (``falkon.ooc_ops.parallel_potrf``).

Sweeps the knobs of the PyTorch implementation and compares it with the C++ kernel (``falkon::parallel_potrf``) on
the same matrices: once with the block sizes ``gpu_cholesky`` chooses today, and once with each block size of the
sweep. Every configuration is checked after its last repetition: the residual ``|L L^T v - A v| / |A v|`` on
random probes, and the strict upper triangle must be unchanged.

Knobs
-----
--blocks-per-gpu  minimum number of blocks per GPU: more blocks give more parallelism but smaller tiles
--work-slots      GPU buffers used to stream trailing-update tiles
--streams         single | copy | full  (see ``parallel_potrf._stream_roles``)
--copy            cuda-python | falkon | torch  (how tiles are copied between host and GPU)
--max-gpu-mem-gb  cap on the memory used per GPU, to force smaller tiles and more host-GPU traffic

Example
-------
    # broad sweep at a moderate size, on every GPU count
    python falkon/benchmarks/timing_benchmarks/parallel_potrf_tuning.py --n 40000 --gpus 1 2 4 --out sweep.json
    # confirm at the target size, with a profiler trace of the best configurations
    python falkon/benchmarks/timing_benchmarks/parallel_potrf_tuning.py --n 100000 --dtype float32 \\
        --blocks-per-gpu 2 4 --streams full --trace traces/ --out confirm.json

Traces open in https://ui.perfetto.dev and show how copies and computations overlap on each stream.
"""

import argparse
import functools
import itertools
import json
import math
import os
import statistics
import time
import traceback

import torch

from falkon.ooc_ops.ooc_utils import calc_block_sizes
from falkon.ooc_ops.parallel_potrf import COPY_BACKENDS, STREAM_MODES, parallel_potrf, potrf_max_block_size
from falkon.utils.tensor_helpers import create_fortran

DTYPES = {"float32": torch.float32, "float64": torch.float64}
RESID_TOL = {"float32": 1e-4, "float64": 1e-10}


# ---------------------------------------------------------------------------------------------------------------
# Matrices and checks
# ---------------------------------------------------------------------------------------------------------------


def fill(A: torch.Tensor, seed: int) -> None:
    """Values in [0, 1) everywhere and ``n`` added to the diagonal.

    The symmetric matrix stored in the lower triangle is then diagonally dominant, hence positive definite, and the
    strict upper triangle holds unrelated data that must survive. Built from two random vectors so that filling a
    large matrix is a fast, multi-threaded elementwise operation. Cholesky timings do not depend on the values.
    """
    g = torch.Generator().manual_seed(seed)
    n = A.shape[0]
    r = torch.rand(n, 1, generator=g, dtype=A.dtype)
    c = torch.rand(1, n, generator=g, dtype=A.dtype)
    torch.add(r, c, out=A)
    A.frac_()
    A.diagonal().add_(n)


def _panels(A: torch.Tensor, chunk: int):
    n = A.shape[0]
    for c0 in range(0, n, chunk):
        yield c0, A[:, c0 : min(c0 + chunk, n)].double()  # column panels are contiguous in column-major order


def sym_matvec(A: torch.Tensor, V: torch.Tensor, chunk: int) -> torch.Tensor:
    """S @ V, where S is the symmetric matrix stored in the lower triangle of A."""
    out = torch.zeros_like(V)
    for c0, C in _panels(A, chunk):
        w = C.shape[1]
        out += torch.tril(C, -c0) @ V[c0 : c0 + w]
        out[c0 : c0 + w] += torch.tril(C, -c0 - 1).T @ V
    return out


def chol_matvec(A: torch.Tensor, V: torch.Tensor, chunk: int) -> torch.Tensor:
    """L @ (L^T @ V), where L is the lower triangle of A."""
    LtV = torch.empty_like(V)
    for c0, C in _panels(A, chunk):
        LtV[c0 : c0 + C.shape[1]] = torch.tril(C, -c0).T @ V
    out = torch.zeros_like(V)
    for c0, C in _panels(A, chunk):
        out += torch.tril(C, -c0) @ LtV[c0 : c0 + C.shape[1]]
    return out


def upper_checksum(A: torch.Tensor, chunk: int) -> float:
    return sum(torch.triu(C, -c0 + 1).sum().item() for c0, C in _panels(A, chunk))


def check_factor(A, V, AV, upper0, chunk):
    """Residual on the probes, and whether the strict upper triangle is unchanged."""
    resid = ((chol_matvec(A, V, chunk) - AV).norm() / AV.norm()).item()
    upper = upper_checksum(A, chunk)
    return resid, abs(upper - upper0) <= 1e-12 * abs(upper0)


# ---------------------------------------------------------------------------------------------------------------
# Implementations and memory
# ---------------------------------------------------------------------------------------------------------------


def run_cpp(A: torch.Tensor, block_sizes, devices) -> None:
    from falkon.c_ext import parallel_potrf as cpp_parallel_potrf

    starts = [0, *itertools.accumulate(block_sizes)][:-1]
    for d in devices:
        torch.cuda.current_stream(d).synchronize()
    cpp_parallel_potrf(
        devices=list(devices),
        block_starts=starts,
        block_ends=[s + b for s, b in zip(starts, block_sizes)],
        block_sizes=list(block_sizes),
        block_devices=[i % len(devices) for i in range(len(block_sizes))],
        block_ids=list(range(len(block_sizes))),
        A=A,
    )


def cpp_max_block_size(n: int, avail_elements: float) -> int:
    """Block size chosen by ``ooc_potrf._parallel_potrf_runner`` (two columns of tiles plus one tile per GPU)."""
    return int(math.floor((math.sqrt(4 * n**2 + 4 * avail_elements) - 2 * n) / 2))


def usable_elements(num_gpus: int, dtype: torch.dtype, max_gpu_mem: float) -> float:
    """Memory usable on every GPU, in elements, computed like ``gpu_cholesky`` does."""
    torch.cuda.empty_cache()
    free = [torch.cuda.mem_get_info(d)[0] for d in range(num_gpus)]
    usable = min(min((f - 300 * 2**20) * 0.95, max_gpu_mem * 0.95) for f in free)
    return usable / dtype.itemsize


def available_copy_backends(requested):
    out = []
    for backend in requested:
        if backend == "cuda-python":
            try:
                from falkon.ooc_ops.parallel_potrf import _make_cuda_python_copy

                _make_cuda_python_copy()
            except ImportError as e:
                print(f"Skipping copy backend 'cuda-python': {e}")
                continue
        out.append(backend)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------------------------


def make_configs(args, n, G, avail, copy_backends):
    """(label, function of A, block sizes, knobs) for every configuration of one problem."""
    devices = list(range(G))
    configs = []
    if not args.no_cpp:
        bs = calc_block_sizes(cpp_max_block_size(n, avail), G, n, 2)
        fn = functools.partial(run_cpp, block_sizes=bs, devices=devices)
        configs.append(("cpp (gpu_cholesky default blocks)", fn, bs, dict(impl="cpp", blocks_per_gpu=None)))
    for bpg in args.blocks_per_gpu:
        # The same block sizes for every knob value, so that the knobs are compared on equal terms.
        bs = calc_block_sizes(potrf_max_block_size(n, avail, max(args.work_slots)), G, n, bpg * G)
        if not args.no_cpp:
            fn = functools.partial(run_cpp, block_sizes=bs, devices=devices)
            configs.append((f"cpp blocks/gpu>={bpg}", fn, bs, dict(impl="cpp", blocks_per_gpu=bpg)))
        for ws, mode, copy in itertools.product(args.work_slots, args.streams, copy_backends):
            knobs = dict(work_slots=ws, stream_mode=mode, copy_backend=copy)
            fn = functools.partial(parallel_potrf, block_sizes=bs, devices=devices, **knobs)
            label = f"torch blocks/gpu>={bpg} slots={ws} {mode} {copy}"
            configs.append((label, fn, bs, dict(impl="torch", blocks_per_gpu=bpg, **knobs)))
    return configs


def measure(args, A, devices, checker, row, fn):
    try:
        times = []
        for _ in range(args.reps):
            fill(A, args.seed)
            for d in devices:
                torch.cuda.synchronize(d)
            t0 = time.perf_counter()
            fn(A)
            times.append(time.perf_counter() - t0)
        resid, upper_ok = checker(A)
        row.update(
            times=times,
            best=min(times),
            median=statistics.median(times),
            tflops=row["n"] ** 3 / 3 / min(times) / 1e12,
            resid=resid,
            upper_ok=upper_ok,
        )
    except Exception as e:  # noqa: BLE001 -- keep sweeping, record what failed
        row["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    torch.cuda.empty_cache()
    return row


def print_row(row):
    if "error" in row:
        status = f"ERROR {row['error']}"
    else:
        ok = row["resid"] < RESID_TOL[row["dtype"]] and row["upper_ok"]
        status = (
            f"best {row['best']:8.2f}s  median {row['median']:8.2f}s  {row['tflops']:6.2f} TFLOP/s  "
            f"resid {row['resid']:.1e}{'' if ok else '  << CHECK FAILED'}"
        )
    print(
        f"n={row['n']} {row['dtype']} gpus={row['gpus']} k={row['blocks']:3d} bs={row['block_size']:6d}  "
        f"{row['label']:46s} {status}",
        flush=True,
    )


def run_problem(args, n, dtype_name, gpu_counts, copy_backends, results):
    """Every configuration for one matrix size and data type."""
    dtype = DTYPES[dtype_name]
    print(f"\n=== n={n} {dtype_name}: allocating {n * n * dtype.itemsize / 2**30:.1f}GB of pinned memory ===")
    A = create_fortran((n, n), dtype=dtype, device="cpu", pin_memory=True)
    fill(A, args.seed)
    V = torch.randn(n, args.probes, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    AV = sym_matvec(A, V, args.chunk)
    checker = functools.partial(check_factor, V=V, AV=AV, upper0=upper_checksum(A, args.chunk), chunk=args.chunk)

    for G in gpu_counts:
        devices = list(range(G))
        avail = usable_elements(G, dtype, args.max_gpu_mem_gb * 2**30)
        configs = make_configs(args, n, G, avail, copy_backends)
        for label, fn, bs, knobs in configs:
            row = dict(n=n, dtype=dtype_name, gpus=G, label=label, blocks=len(bs), block_size=max(bs), **knobs)
            results.append(measure(args, A, devices, checker, row, fn))
            print_row(results[-1])
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)
        if args.trace:
            write_traces(args, results, configs, A, n, dtype_name, G)


def write_traces(args, results, configs, A, n, dtype_name, G):
    """Profile the best PyTorch configuration and the C++ default once, for a side-by-side look at the streams."""
    from torch.profiler import ProfilerActivity, profile

    os.makedirs(args.trace, exist_ok=True)
    rows = [r for r in results if (r["n"], r["dtype"], r["gpus"]) == (n, dtype_name, G) and "error" not in r]
    best_torch = min((r for r in rows if r["impl"] == "torch"), key=lambda r: r["best"], default=None)
    wanted = {"cpp (gpu_cholesky default blocks)": "cpp"}
    if best_torch is not None:
        wanted[best_torch["label"]] = "torch"
    for label, fn, _, _ in configs:
        if label not in wanted:
            continue
        fill(A, args.seed)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn(A)
        path = os.path.join(args.trace, f"potrf_{wanted[label]}_n{n}_{dtype_name}_{G}gpu.json")
        prof.export_chrome_trace(path)
        print(f"Trace of [{label}] written to {path}")


def print_summary(results):
    print("\n=== Summary: best time per problem (speedup of the PyTorch version vs the C++ kernel) ===")
    ok = [r for r in results if "error" not in r]
    for key in sorted({(r["n"], r["dtype"], r["gpus"]) for r in ok}):
        rows = [r for r in ok if (r["n"], r["dtype"], r["gpus"]) == key]
        torch_rows = [r for r in rows if r["impl"] == "torch"]
        if not torch_rows:
            continue
        bt = min(torch_rows, key=lambda r: r["best"])
        line = f"n={key[0]} {key[1]} gpus={key[2]}: torch {bt['best']:.2f}s [{bt['label']}, k={bt['blocks']}]"
        cpp_default = [r for r in rows if r["impl"] == "cpp" and r["blocks_per_gpu"] is None]
        if cpp_default:
            line += f" | cpp default {cpp_default[0]['best']:.2f}s ({cpp_default[0]['best'] / bt['best']:.2f}x)"
        cpp_best = min((r for r in rows if r["impl"] == "cpp"), key=lambda r: r["best"], default=None)
        if cpp_best is not None:
            line += f" | cpp best {cpp_best['best']:.2f}s [{cpp_best['label']}] ({cpp_best['best'] / bt['best']:.2f}x)"
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[40_000], help="matrix sizes")
    p.add_argument("--dtype", nargs="+", default=["float32", "float64"], choices=list(DTYPES))
    p.add_argument("--gpus", type=int, nargs="+", default=None, help="GPU counts to test (default: all GPUs)")
    p.add_argument("--blocks-per-gpu", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--work-slots", type=int, nargs="+", default=[2])
    p.add_argument("--streams", nargs="+", default=list(STREAM_MODES), choices=STREAM_MODES)
    p.add_argument("--copy", nargs="+", default=["cuda-python", "falkon"], choices=COPY_BACKENDS)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--max-gpu-mem-gb", type=float, default=math.inf)
    p.add_argument("--no-cpp", action="store_true", help="skip the C++ kernel")
    p.add_argument("--probes", type=int, default=4, help="random vectors for the residual check")
    p.add_argument("--chunk", type=int, default=1024, help="column chunk for the CPU-side checks")
    p.add_argument("--trace", default=None, help="directory for profiler traces of the best configurations")
    p.add_argument("--out", default="parallel_potrf_tuning.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.cuda.init()
    gpu_counts = args.gpus or [torch.cuda.device_count()]
    if max(gpu_counts) > torch.cuda.device_count():
        p.error(f"Asked for {max(gpu_counts)} GPUs, found {torch.cuda.device_count()}.")
    copy_backends = available_copy_backends(args.copy)

    results = []
    for n, dtype_name in itertools.product(args.n, args.dtype):
        run_problem(args, n, dtype_name, gpu_counts, copy_backends, results)
    print_summary(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
