"""Performance tuning for the PyTorch multi-GPU Cholesky (``falkon.ooc_ops.parallel_potrf``).

Sweep mode (default) runs every combination of the knobs and compares the PyTorch implementation with the C++
kernel (``falkon::parallel_potrf``) on the same matrices: once with the block sizes ``gpu_cholesky`` chooses today,
and once with each block size of the sweep. Every configuration is checked after its last repetition: the residual
``|L L^T v - A v| / |A v|`` on random probes, and the strict upper triangle must be unchanged.

Profile mode (``--profile DIR``) runs a single configuration (one value per knob) and writes, for the PyTorch
implementation and the C++ kernel:
  - ``*_trace.json``: profiler trace with every kernel, copy and allocation, each GPU operation labelled with the
    tile it works on. Open it in https://ui.perfetto.dev.
  - ``*_memory.pickle``: CUDA memory snapshot (allocations over time, with Python stacks). Open it in
    https://pytorch.org/memory_viz.
and prints peak memory per GPU against the budget, how busy each GPU's compute and copy engines were, and the most
expensive operations.

Knobs
-----
--blocks-per-gpu  minimum number of blocks per GPU: more blocks give more parallelism but smaller tiles. ``auto``:
                  the block sizes ``choose_block_sizes`` picks from the measured hardware (printed once per problem)
--work-slots      GPU buffers used to stream trailing-update tiles
--streams         single | copy | full  (see ``parallel_potrf._stream_roles``)
--max-gpu-mem-gb  cap on the memory used per GPU, to force smaller tiles and more host-GPU traffic

Example
-------
    # broad sweep at a moderate size, on every GPU count
    python falkon/tests/parallel_potrf_tuning.py --n 40000 --gpus 1 2 4 --out sweep.json
    # profile one configuration (the sweep summary prints the options of the best one)
    python falkon/tests/parallel_potrf_tuning.py --profile prof/ --n 40000 --dtype float32 --gpus 2 \\
        --blocks-per-gpu 4 --work-slots 2 --streams full
"""

import argparse
import collections
import dataclasses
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
from falkon.ooc_ops.parallel_potrf import (
    STREAM_MODES,
    choose_block_sizes,
    measure_potrf_hardware,
    parallel_potrf,
    potrf_max_block_size,
)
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


# ---------------------------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------------------------


def blocks_per_gpu_arg(value: str):
    return value if value == "auto" else int(value)


def block_sizes_for(bpg, n, G, dtype, avail, work_slots):
    """Block sizes for a ``--blocks-per-gpu`` value, within the memory budget, and the hardware measured for
    ``auto`` (None otherwise)."""
    max_block_size = potrf_max_block_size(n, avail, work_slots)
    if bpg == "auto":
        hardware = measure_potrf_hardware(tuple(range(G)), dtype, min(4096, max_block_size))
        return choose_block_sizes(n, G, dtype, max_block_size, hardware, work_slots), hardware
    return calc_block_sizes(max_block_size, G, n, bpg * G), None


def make_configs(args, n, G, dtype, avail):
    """(label, function of A, block sizes, knobs) for every configuration of one problem."""
    devices = list(range(G))
    configs = []
    if not args.no_cpp:
        bs = calc_block_sizes(cpp_max_block_size(n, avail), G, n, 2)
        fn = functools.partial(run_cpp, block_sizes=bs, devices=devices)
        configs.append(("cpp (gpu_cholesky default blocks)", fn, bs, dict(impl="cpp", blocks_per_gpu=None)))
    for bpg in args.blocks_per_gpu:
        # The same block sizes for every knob value, so that the knobs are compared on equal terms; except with
        # "auto", where the choice depends on the number of work slots.
        bs, _ = block_sizes_for(bpg, n, G, dtype, avail, max(args.work_slots))
        if not args.no_cpp:
            fn = functools.partial(run_cpp, block_sizes=bs, devices=devices)
            configs.append((f"cpp blocks/gpu>={bpg}", fn, bs, dict(impl="cpp", blocks_per_gpu=bpg)))
        for ws, mode in itertools.product(args.work_slots, args.streams):
            knobs = dict(work_slots=ws, stream_mode=mode)
            if bpg == "auto":
                bs, hardware = block_sizes_for(bpg, n, G, dtype, avail, ws)
                knobs["hardware"] = dataclasses.asdict(hardware)  # type: ignore[arg-type]  # not None with "auto"
            fn = functools.partial(parallel_potrf, block_sizes=bs, devices=devices, **knobs)
            label = f"torch blocks/gpu>={bpg} slots={ws} {mode}"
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


def run_problem(args, n, dtype_name, gpu_counts, results):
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
        configs = make_configs(args, n, G, dtype, avail)
        hw = next((knobs["hardware"] for *_, knobs in configs if "hardware" in knobs), None)
        if hw is not None:
            print(
                f"gpus={G} {dtype_name}: measured GEMM {hw['gemm_flops'] / 1e12:.1f} TFLOP/s and "
                f"{hw['copy_bandwidth'] / 1e9:.1f} GB/s per GPU and direction (all GPUs copying both ways)"
            )
        for label, fn, bs, knobs in configs:
            row = dict(n=n, dtype=dtype_name, gpus=G, label=label, blocks=len(bs), block_size=max(bs), **knobs)
            results.append(measure(args, A, devices, checker, row, fn))
            print_row(results[-1])
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)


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


def print_trace_summary(trace_path: str) -> None:
    """Per GPU: share of time its compute and copy engines were busy, and copy volume and bandwidth.

    Percentages are over the span from the first to the last GPU operation on any GPU, so time a GPU spends
    waiting for the others counts as idle.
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
        kind = "compute"
        if e["cat"] == "gpu_memcpy":
            kind = "h2d" if "HtoD" in e["name"] else "d2h" if "DtoH" in e["name"] else "other copies"
            nbytes[device, kind] += e.get("args", {}).get("bytes", 0)
        busy[device][kind].append((e["ts"], e["ts"] + e["dur"]))
    print(f"GPU activity over {span / 1e6:.2f}s (first to last GPU operation, all GPUs):")
    for device in sorted(busy, key=str):
        parts = []
        for kind in ("compute", "h2d", "d2h"):
            t = _union_length(busy[device][kind])
            part = f"{kind} {100 * t / span:5.1f}%"
            if kind != "compute" and t > 0:
                gb = nbytes[device, kind] / 2**30
                part += f" ({gb:6.1f}GB, {gb / (t / 1e6):5.1f}GB/s)"
            parts.append(part)
        idle = span - _union_length([iv for ivs in busy[device].values() for iv in ivs])
        parts.append(f"nothing running {100 * idle / span:5.1f}%")
        print(f"  GPU {device}: " + " | ".join(parts))


def profile_run(args, G):
    """One configuration: a warm-up, a timed run, then a run under the profiler and the CUDA memory recorder."""
    from torch.profiler import ProfilerActivity, profile

    n, dtype_name = args.n[0], args.dtype[0]
    bpg, ws, mode = args.blocks_per_gpu[0], args.work_slots[0], args.streams[0]
    dtype = DTYPES[dtype_name]
    devices = list(range(G))
    os.makedirs(args.profile, exist_ok=True)

    print(f"Allocating {n * n * dtype.itemsize / 2**30:.1f}GB of pinned memory")
    A = create_fortran((n, n), dtype=dtype, device="cpu", pin_memory=True)
    fill(A, args.seed)
    V = torch.randn(n, args.probes, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    AV = sym_matvec(A, V, args.chunk)
    upper0 = upper_checksum(A, args.chunk)
    budget = usable_elements(G, dtype, args.max_gpu_mem_gb * 2**30)
    bs, _ = block_sizes_for(bpg, n, G, dtype, budget, ws)
    print(
        f"n={n} {dtype_name} gpus={G} blocks={len(bs)} (size {max(bs)}) work_slots={ws} streams={mode}; "
        f"memory budget {budget * dtype.itemsize / 2**30:.2f}GB per GPU"
    )
    runs = {
        "torch": functools.partial(parallel_potrf, block_sizes=bs, devices=devices, work_slots=ws, stream_mode=mode)
    }
    if not args.no_cpp:
        runs["cpp"] = functools.partial(run_cpp, block_sizes=bs, devices=devices)

    def reset_matrix():
        fill(A, args.seed)
        for d in devices:
            torch.cuda.synchronize(d)

    def timed(fn):
        t_start = time.perf_counter()
        fn(A)
        return time.perf_counter() - t_start

    for name, fn in runs.items():
        reset_matrix()
        timed(fn)  # warm-up: CUDA contexts, cuBLAS/cuSOLVER handles, allocator pools
        reset_matrix()
        elapsed = timed(fn)
        reset_matrix()  # outside the profiler, so the trace holds only the factorization
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        stem = os.path.join(args.profile, f"{name}_n{n}_{dtype_name}_{G}gpu")
        torch.cuda.memory._record_memory_history(max_entries=1_000_000, stacks="python")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True) as prof:
            elapsed_prof = timed(fn)
        torch.cuda.memory._dump_snapshot(f"{stem}_memory.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)
        prof.export_chrome_trace(f"{stem}_trace.json")
        resid, upper_ok = check_factor(A, V, AV, upper0, args.chunk)

        print(f"\n=== {name} ===")
        print(
            f"{elapsed:.2f}s ({n**3 / 3 / elapsed / 1e12:.2f} TFLOP/s), {elapsed_prof:.2f}s under the profiler; "
            f"residual {resid:.1e}, upper triangle {'unchanged' if upper_ok else 'MODIFIED'}"
        )
        for d in devices:
            print(
                f"GPU {d}: peak allocated {torch.cuda.max_memory_allocated(d) / 2**30:.2f}GB, "
                f"peak reserved {torch.cuda.max_memory_reserved(d) / 2**30:.2f}GB "
                f"(budget {budget * dtype.itemsize / 2**30:.2f}GB)"
            )
        print_trace_summary(f"{stem}_trace.json")
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=15))
        print(f"Trace: {stem}_trace.json (https://ui.perfetto.dev)")
        print(f"Memory snapshot: {stem}_memory.pickle (https://pytorch.org/memory_viz)")
        torch.cuda.empty_cache()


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
        auto = [r for r in torch_rows if r["blocks_per_gpu"] == "auto"]
        if auto:
            ba = min(auto, key=lambda r: r["best"])
            line += f" | auto {ba['best']:.2f}s [k={ba['blocks']}] ({ba['best'] / bt['best']:.2f}x the best)"
        cpp_default = [r for r in rows if r["impl"] == "cpp" and r["blocks_per_gpu"] is None]
        if cpp_default:
            line += f" | cpp default {cpp_default[0]['best']:.2f}s ({cpp_default[0]['best'] / bt['best']:.2f}x)"
        cpp_best = min((r for r in rows if r["impl"] == "cpp"), key=lambda r: r["best"], default=None)
        if cpp_best is not None:
            line += f" | cpp best {cpp_best['best']:.2f}s [{cpp_best['label']}] ({cpp_best['best'] / bt['best']:.2f}x)"
        print(line)
        print(
            f"    profile it with: --profile DIR --n {key[0]} --dtype {key[1]} --gpus {key[2]} "
            f"--blocks-per-gpu {bt['blocks_per_gpu']} --work-slots {bt['work_slots']} --streams {bt['stream_mode']}"
        )


SWEEP_DEFAULTS = dict(
    dtype=["float32", "float64"], blocks_per_gpu=["auto", 1, 2, 4, 8], work_slots=[2], streams=list(STREAM_MODES)
)
PROFILE_DEFAULTS = dict(dtype=["float32"], blocks_per_gpu=["auto"], work_slots=[2], streams=["full"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[40_000], help="matrix sizes")
    p.add_argument("--dtype", nargs="+", choices=list(DTYPES), help=f"default: {SWEEP_DEFAULTS['dtype']}")
    p.add_argument("--gpus", type=int, nargs="+", default=None, help="GPU counts to test (default: all GPUs)")
    p.add_argument(
        "--blocks-per-gpu",
        type=blocks_per_gpu_arg,
        nargs="+",
        help=f"integers or 'auto' (default: {SWEEP_DEFAULTS['blocks_per_gpu']})",
    )
    p.add_argument("--work-slots", type=int, nargs="+", help=f"default: {SWEEP_DEFAULTS['work_slots']}")
    p.add_argument("--streams", nargs="+", choices=STREAM_MODES, help=f"default: {SWEEP_DEFAULTS['streams']}")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--max-gpu-mem-gb", type=float, default=math.inf)
    p.add_argument("--no-cpp", action="store_true", help="skip the C++ kernel")
    p.add_argument("--probes", type=int, default=4, help="random vectors for the residual check")
    p.add_argument("--chunk", type=int, default=1024, help="column chunk for the CPU-side checks")
    p.add_argument(
        "--profile",
        metavar="DIR",
        default=None,
        help=f"profile a single configuration and write traces to DIR (defaults: {PROFILE_DEFAULTS})",
    )
    p.add_argument("--out", default="parallel_potrf_tuning.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.cuda.init()
    args.gpus = args.gpus or [torch.cuda.device_count()]
    if max(args.gpus) > torch.cuda.device_count():
        p.error(f"Asked for {max(args.gpus)} GPUs, found {torch.cuda.device_count()}.")
    for key, value in (PROFILE_DEFAULTS if args.profile else SWEEP_DEFAULTS).items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    if args.profile:
        multi = [
            k for k in ("n", "dtype", "gpus", "blocks_per_gpu", "work_slots", "streams") if len(getattr(args, k)) > 1
        ]
        if multi:
            p.error(f"--profile runs a single configuration: give one value for {', '.join(multi)}.")
        profile_run(args, args.gpus[0])
    else:
        results = []
        for n, dtype_name in itertools.product(args.n, args.dtype):
            run_problem(args, n, dtype_name, args.gpus, results)
        print_summary(results)
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
