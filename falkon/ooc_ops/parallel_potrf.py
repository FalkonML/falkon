"""Multi-GPU, out-of-core Cholesky factorization written with PyTorch operations.

This is an alternative to the C++/CUDA ``falkon::parallel_potrf`` kernel. The matrix lives in host memory and is
factorized in place, tile by tile, on one or more GPUs. Only the lower triangle is read and written, so the strict
upper triangle may hold unrelated data (the Falkon preconditioner stores a second factor there).

Algorithm
---------
Right-looking tiled Cholesky with one step of look-ahead. Each block-row is owned by one GPU, which performs every
update of the tiles in that row. Rows are dealt to the GPUs back and forth (see ``_block_owners``), which balances the
work better than the C++ kernel's ``b % num_gpus``. At step ``i``:

1. TRSM: the owner of each row ``b > i`` computes ``L[b, i] = A[b, i] L[i, i]^-T`` and writes it to host.
2. Each GPU fetches the tiles ``L[y, i]`` it needs from the other GPUs (through host memory).
3. Look-ahead: column ``i + 1`` is updated first and stays on the GPU, and ``A[i + 1, i + 1]`` is factorized
   immediately, so the next step's TRSM does not wait for the rest of the trailing update.
4. The other trailing tiles, ``A[b, y] -= L[b, i] L[y, i]^T`` for ``y >= i + 2``, are streamed through a small
   ring of GPU buffers: load, update, store.

Concurrency
-----------
A single Python thread enqueues all the work. Dependencies between streams (and between GPUs) are CUDA events: a
stream that needs data produced elsewhere waits on the event recorded after that data was produced. Waits happen
on the GPUs, never on the host, so the host can enqueue the whole factorization ahead of the GPUs. All GPU memory,
scratch space included, is allocated up front and reused only after events say its previous contents are no longer
needed: memory use does not grow with the amount of queued work, and the caching allocator never has to free memory
(``cudaFree`` synchronizes the device). Every event is recorded before anything waits on it, and the enqueue order is
a valid sequential order of the algorithm, so the schedule cannot deadlock.

Host-device tile copies are strided 2D copies (``cudaMemcpy2DAsync`` from ``cuda-python``), which PyTorch does not
offer asynchronously. Each tile operation is labelled with ``record_function``, so profiler traces show which tile
every kernel and copy belongs to.
"""

import dataclasses
import functools
import itertools
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch
from torch.profiler import record_function

from falkon.options import CholeskyOptions
from falkon.utils.helpers import sizeof_dtype

from .ooc_utils import calc_block_sizes

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    try:
        from cuda import cudart  # cuda-python < 12.6
    except ImportError:
        warnings.warn(
            "No CUDART bindings were found. This will likely raise errors downstream. "
            "Please install the `cuda-bindings` package."
        )
        cudart = None  # parallel_potrf raises; the schedule can still be imported and tested on CPU

__all__ = (
    "parallel_potrf",
    "parallel_potrf_runner",
    "potrf_max_block_size",
    "choose_block_sizes",
    "measure_potrf_hardware",
    "PotrfHardware",
    "STREAM_MODES",
)

# Every stream the schedule uses has a role. Depending on the stream mode, roles share streams:
#  - "single": one stream per GPU (no overlap; a baseline).
#  - "copy":   one compute stream, one host-to-device and one device-to-host stream per GPU.
#  - "full":   like "copy", but the critical path (POTRF, TRSM, look-ahead) gets its own high-priority compute
#              stream and its own copy streams, so it is not queued behind the bulk of the trailing update.
_ROLES = ("crit", "bulk", "h2d_crit", "h2d_bulk", "d2h_crit", "d2h_bulk")
STREAM_MODES = ("single", "copy", "full")


def _stream_roles(mode: str, new_stream: Callable[[int], Any]) -> Dict[str, Any]:
    """Map roles to streams. ``new_stream(priority)`` creates a stream (lower number = higher priority)."""
    if mode == "single":
        return dict.fromkeys(_ROLES, new_stream(0))
    if mode == "copy":
        comp, h2d, d2h = new_stream(0), new_stream(0), new_stream(0)
        return {"crit": comp, "bulk": comp, "h2d_crit": h2d, "h2d_bulk": h2d, "d2h_crit": d2h, "d2h_bulk": d2h}
    if mode == "full":
        roles = {r: new_stream(0) for r in _ROLES}
        roles["crit"] = new_stream(-1)
        return roles
    raise ValueError(f"Unknown stream mode {mode!r}. Valid modes: {STREAM_MODES}")


def async_copy(dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
    es = dst.element_size()
    (err,) = cudart.cudaMemcpy2DAsync(
        dst.data_ptr(),
        dst.stride(1) * es,
        src.data_ptr(),
        src.stride(1) * es,
        dst.shape[0] * es,
        dst.shape[1],
        cudart.cudaMemcpyKind.cudaMemcpyDefault,
        stream.cuda_stream,
    )
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync failed with {err}")


# ---------------------------------------------------------------------------------------------------------------
# Runtime: where the schedule's operations are executed. The tests use a CPU stand-in with the same interface that
# executes the queued work in random orders allowed by the dependencies, to check the synchronization logic.
# ---------------------------------------------------------------------------------------------------------------


class _CudaRuntime:
    def __init__(self, devices: Sequence[int], stream_mode: str):
        self.devices = [torch.device("cuda", d) for d in devices]
        self._roles = []
        for dev in self.devices:
            with torch.cuda.device(dev):
                roles = _stream_roles(stream_mode, lambda prio: torch.cuda.Stream(priority=prio))
                current = torch.cuda.current_stream()
                for s in set(roles.values()):
                    s.wait_stream(current)  # start after the work already queued on this device
            self._roles.append(roles)

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    def streams(self, d: int) -> Dict[str, torch.cuda.Stream]:
        return self._roles[d]

    def alloc(self, d: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(numel, dtype=dtype, device=self.devices[d])

    def launch(self, d: int, stream, fn: Callable[[], None]) -> None:
        with torch.cuda.device(self.devices[d]), torch.cuda.stream(stream):
            fn()

    def record(self, stream) -> torch.cuda.Event:
        ev = torch.cuda.Event()
        ev.record(stream)
        return ev

    def wait(self, d: int, stream, ev: torch.cuda.Event) -> None:
        stream.wait_event(ev)  # a no-op on the GPU if ev was recorded on the same stream

    def copy(self, d: int, stream, dst: torch.Tensor, src: torch.Tensor) -> None:
        # cudaMemcpy2DAsync needs the stream's device to be current
        with torch.cuda.stream(stream), torch.cuda.device(self.devices[d]):
            async_copy(dst, src, stream)

    def finish(self) -> None:
        for roles in self._roles:
            for s in set(roles.values()):
                s.synchronize()


# ---------------------------------------------------------------------------------------------------------------
# Tile kernels. Tiles are column-major; only the lower triangle of diagonal tiles belongs to the factorization.
# `scratch` is a preallocated tile, private to the stream the kernel runs on.
# ---------------------------------------------------------------------------------------------------------------


def _potrf_tile(t: torch.Tensor, scratch: torch.Tensor, i: int, infos: List) -> None:
    info = torch.empty((), dtype=torch.int32, device=t.device)
    torch.linalg.cholesky_ex(t, out=(scratch, info))  # reads the lower triangle only; no host sync
    t.triu_(1).add_(scratch)  # write the factor, keep the strict upper triangle
    infos.append((i, info))


def _trsm_tile(t: torch.Tensor, Lii: torch.Tensor) -> None:
    # t <- t @ Lii^-T. Only the lower triangle of Lii is referenced.
    torch.linalg.solve_triangular(Lii.mT, t, upper=True, left=False, out=t)


def _update_tile(t: torch.Tensor, Lb: torch.Tensor, Ly: torch.Tensor, scratch: torch.Tensor, diagonal: bool) -> None:
    if diagonal:  # SYRK: leave the strict upper triangle alone
        t.sub_(torch.mm(Lb, Lb.mT, out=scratch).tril_())
    else:
        t.addmm_(Lb, Ly.mT, alpha=-1)


# ---------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------


def _block_owners(num_blocks: int, num_devices: int) -> List[int]:
    """GPU owning each block-row, dealt back and forth: ``0, 1, ..., G-1, G-1, ..., 1, 0, 0, 1, ...``.

    Row ``b`` receives about ``b^2 / 2`` tile updates, so with ``b % G`` the last GPU of every round of ``G`` rows
    gets the most work, and the differences add up: with 4 GPUs and 4 rows each, the busiest GPU does 29% more than
    the average. Reversing every other round cancels them out (8% in the same case).
    """
    G = num_devices
    return [b % G if (b // G) % 2 == 0 else G - 1 - b % G for b in range(num_blocks)]


class PotrfGPUState:
    """Per-GPU state of the schedule."""

    def __init__(self, rt: _CudaRuntime, dev: int, k: int, tile_numel: int, work_slots: int, dtype: torch.dtype):
        self.dev = dev
        self.streams = rt.streams(dev)
        # Two buffers of k tiles: column j of the factorization lives in buffer j % 2, tile (y, j) in slot y.
        self.cols = [
            rt.alloc(dev, k * tile_numel, dtype),
            rt.alloc(dev, k * tile_numel, dtype),
        ]
        # Ring of buffers for the trailing-update tiles that are not kept on the GPU.
        self.work = rt.alloc(dev, work_slots * tile_numel, dtype)
        self.work_free: List[Any] = [None] * work_slots  # event after which a work slot may be overwritten
        self.next_slot = 0
        # One scratch tile per compute role (the roles may run concurrently).
        self.scratch = {role: rt.alloc(dev, tile_numel, dtype) for role in ("crit", "bulk")}
        self.ready: dict[tuple[int, int], Any] = {}  # (y, j) -> event after which tile (y, j) is valid on the GPU
        self.col_free: dict[int, list] = {}  # j -> events after which column j's buffer is no longer used

    def s(self, role: str):
        return self.streams[role]


@torch.no_grad()
def _potrf_schedule(A: torch.Tensor, block_sizes: Sequence[int], rt: _CudaRuntime, work_slots: int) -> None:
    tot_tiles = len(block_sizes)
    G = min(rt.num_devices, tot_tiles)  # extra GPUs would have no rows
    starts = [0, *itertools.accumulate(block_sizes)]
    tile_numel = max(block_sizes) ** 2
    owner = _block_owners(tot_tiles, G)
    rows = [[b for b in range(tot_tiles) if owner[b] == d] for d in range(G)]
    devs = [PotrfGPUState(rt, d, tot_tiles, tile_numel, work_slots, A.dtype) for d in range(G)]
    infos: List = []
    # (b, j) -> event after the latest write of tile (b, j) to host memory
    host_ready: dict[tuple[int, int], torch.cuda.Event] = {}

    def host(b, j):
        return A[starts[b] : starts[b + 1], starts[j] : starts[j + 1]]

    def as_tile(flat: torch.Tensor, slot: int, b: int, j: int) -> torch.Tensor:
        """column-contiguous tile (b, j) in slot `slot` of a flat buffer"""
        r, c = block_sizes[b], block_sizes[j]
        return flat[slot * tile_numel : slot * tile_numel + r * c].view(c, r).mT

    def col_tile(dev: PotrfGPUState, row: int, col: int):
        return as_tile(dev.cols[col % 2], row, row, col)

    def scratch(dev: PotrfGPUState, role, b: int):
        return as_tile(dev.scratch[role], 0, b, b)

    def wait_all(dev: PotrfGPUState, role, events):
        for ev in events:
            rt.wait(dev.dev, dev.s(role), ev)

    def load(dev: PotrfGPUState, role: str, dst: torch.Tensor, b: int, j: int) -> torch.cuda.Event:
        if (b, j) in host_ready:
            rt.wait(dev.dev, dev.s(role), host_ready[(b, j)])
        with record_function(f"h2d {b},{j}"):
            rt.copy(dev.dev, dev.s(role), dst, host(b, j))
        return rt.record(dev.s(role))

    def store(dev: PotrfGPUState, role, src, src_ready, b, j) -> torch.cuda.Event:
        rt.wait(dev.dev, dev.s(role), src_ready)
        with record_function(f"d2h {b},{j}"):
            rt.copy(dev.dev, dev.s(role), host(b, j), src)
        host_ready[(b, j)] = ev = rt.record(dev.s(role))
        return ev

    def compute(dev: PotrfGPUState, role, name, fn, *deps) -> torch.cuda.Event:
        wait_all(dev, role, deps)
        with record_function(name):
            rt.launch(dev.dev, dev.s(role), fn)
        return rt.record(dev.s(role))

    def potrf(dev: PotrfGPUState, i):
        t = col_tile(dev, i, i)
        fn = functools.partial(_potrf_tile, t, scratch(dev, "crit", i), i, infos)
        dev.ready[(i, i)] = ev = compute(dev, "crit", f"potrf {i}", fn, dev.ready[(i, i)])
        store(dev, "d2h_crit", t, ev, i, i)

    def update(dev: PotrfGPUState, role, t, t_ready, b, y, i):
        """t -= L[b, i] @ L[y, i]^T"""
        fn = functools.partial(
            _update_tile,
            t,
            col_tile(dev, b, i),
            col_tile(dev, y, i),
            scratch(dev, role, b),
            diagonal=b == y,
        )
        name = f"{'syrk' if b == y else 'gemm'} {b},{y} (step {i})"
        return compute(dev, role, name, fn, t_ready, dev.ready[(b, i)], dev.ready[(y, i)])

    # Column 0 is loaded by the owners of its tiles
    for dev in devs:
        for b in rows[dev.dev]:
            dev.ready[(b, 0)] = load(dev, "h2d_crit", col_tile(dev, b, 0), b, 0)
    # the first diagonal tile is factorized right away.
    potrf(devs[owner[0]], 0)

    for i in range(tot_tiles - 1):
        # 1. TRSM on column i, by the owners of rows b > i. Results go to host right away: other GPUs need them.
        for dev in devs:
            mine = [b for b in rows[dev.dev] if b > i]
            if not mine:
                continue
            if (i, i) not in dev.ready:  # the diagonal tile was factorized on another GPU
                dev.ready[(i, i)] = load(dev, "h2d_crit", col_tile(dev, i, i), i, i)
            for b in mine:
                t = col_tile(dev, b, i)
                fn = functools.partial(_trsm_tile, t, col_tile(dev, i, i))
                dev.ready[(b, i)] = ev = compute(dev, "crit", f"trsm {b},{i}", fn, dev.ready[(b, i)], dev.ready[(i, i)])
                store(dev, "d2h_crit", t, ev, b, i)

        for dev in devs:
            mine = [b for b in rows[dev.dev] if b > i]
            if not mine:
                continue
            # 2. Fetch the tiles of column i owned by other GPUs. Tile (i + 1, i) is on the critical path.
            #    Column i's buffer last held column i - 2. h2d_crit waited for it at step i - 1 (look-ahead).
            wait_all(dev, "h2d_bulk", dev.col_free.get(i - 2, ()))
            for y in range(i + 1, max(mine) + 1):
                if owner[y] != dev.dev:
                    role = "h2d_crit" if y == i + 1 else "h2d_bulk"
                    dev.ready[(y, i)] = load(dev, role, col_tile(dev, y, i), y, i)
            # 3. Look-ahead: update this GPU's tiles of column i + 1 and keep them on the GPU for the next TRSM.
            #    Column i + 1's buffer last held column i - 1.
            wait_all(dev, "h2d_crit", dev.col_free.get(i - 1, ()))
            for b in mine:
                ld = load(dev, "h2d_crit", col_tile(dev, b, i + 1), b, i + 1)
                dev.ready[(b, i + 1)] = update(dev, "crit", col_tile(dev, b, i + 1), ld, b, i + 1, i)
                if b == i + 1:
                    potrf(dev, i + 1)
            # 4. The rest of the trailing update, streamed through the work ring.
            for b in mine:
                for y in range(i + 2, b + 1):
                    slot = dev.next_slot
                    dev.next_slot = (slot + 1) % work_slots
                    if dev.work_free[slot] is not None:
                        rt.wait(dev.dev, dev.s("h2d_bulk"), dev.work_free[slot])
                    t = as_tile(dev.work, slot, b, y)
                    ld = load(dev, "h2d_bulk", t, b, y)
                    ev = update(dev, "bulk", t, ld, b, y, i)
                    dev.work_free[slot] = store(dev, "d2h_bulk", t, ev, b, y)
            # Column i's buffer is free once this step's computations and column stores are done.
            dev.col_free[i] = [rt.record(dev.s(role)) for role in ("crit", "bulk", "d2h_crit")]
            dev.col_free.pop(i - 2, None)
            dev.ready = {key: ev for key, ev in dev.ready.items() if key[1] > i}

    rt.finish()
    for i, info in sorted(infos, key=lambda x: x[0]):
        if int(info) != 0:
            raise RuntimeError(
                f"Cholesky decomposition failed: the leading minor of order {starts[i] + int(info)} "
                "is not positive definite."
            )


# ---------------------------------------------------------------------------------------------------------------
# Block sizes: a model of the run time, and a quick benchmark of the hardware it depends on
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PotrfHardware:
    """Speed of each GPU, for one data type.

    gemm_flops
        Throughput of a large matrix product (flop/s).
    copy_bandwidth
        Host-GPU bandwidth in each direction while every GPU copies both ways at once (bytes/s). GPUs share PCIe
        switches and host memory, so this is often well below the bandwidth of a lone copy.
    """

    gemm_flops: float
    copy_bandwidth: float


# Costs measured in a profile of parallel_potrf on A100s (n=50000, float32, 2 GPUs, tiles of 6250).
_TRSM_SPEED = 0.63  # TRSM flop rate relative to GEMM
_POTRF_SPEED = 0.37  # POTRF flop rate relative to GEMM
_GPU_LATENCY = 10e-6  # added to every kernel and copy
_HOST_TILE = 260e-6  # host time to enqueue the load, update and store of a trailing tile
_HOST_OP = 100e-6  # host time to enqueue any other tile operation
_HOST_TRSM_KERNEL = 12e-6  # extra host time per TRSM kernel: cuBLAS launches one per 64 columns
# The host enqueues work while the GPUs run, but not always far enough ahead: this fraction of the shorter of the
# two times adds to the longer one (fitted to the A100 runs).
_HOST_GPU_EXPOSED = 0.5


def _estimate_time(n: int, num_blocks: int, num_devices: int, elem_size: int, hw: PotrfHardware, work_slots: int):
    """Rough run time, in seconds, of ``_potrf_schedule`` with ``num_blocks`` blocks of equal size.

    Each step takes as long as the slowest of: the chain the next step waits for (TRSM of the tile below the
    diagonal, its trip through host memory to the other GPUs, look-ahead SYRK, POTRF), and each GPU's computation,
    loads and stores. The single host thread that enqueues all the work runs alongside.
    """
    T = num_blocks
    G = min(num_devices, T)
    b = n / T
    copy = b * b * elem_size / hw.copy_bandwidth + _GPU_LATENCY
    gemm = 2 * b**3 / hw.gemm_flops + _GPU_LATENCY  # SYRK too: it is computed as a full product
    trsm = b**3 / (hw.gemm_flops * _TRSM_SPEED) + _GPU_LATENCY
    potrf = b**3 / 3 / (hw.gemm_flops * _POTRF_SPEED) + _GPU_LATENCY
    # A work slot is reused once its load, update and store are done: with few slots they do not overlap fully.
    ring = max(gemm, copy, (2 * copy + gemm) / work_slots)
    host_trsm = _HOST_OP + _HOST_TRSM_KERNEL * math.ceil(b / 64)
    owner = _block_owners(T, G)
    rows = [[r for r in range(T) if owner[r] == d] for d in range(G)]
    gpu_time, host_time = copy + potrf, 0.0
    for i in range(T - 1):
        step = trsm + gemm + potrf + (2 * copy if G > 1 else 0)
        for d in range(G):
            mine = [r for r in rows[d] if r > i]
            if not mine:
                continue
            updates = sum(r - i for r in mine)  # tiles (r, y) with i < y <= r
            fetched = max(mine) - i - len(mine) + (owner[i] != d)  # tiles of column i from other GPUs
            compute = len(mine) * (trsm + gemm) + (updates - len(mine)) * ring
            step = max(step, compute, (updates + fetched) * copy)
            host_time += updates * _HOST_TILE + len(mine) * host_trsm + fetched * _HOST_OP
        gpu_time += step
    return max(gpu_time, host_time) + _HOST_GPU_EXPOSED * min(gpu_time, host_time)


def choose_block_sizes(
    n: int,
    num_devices: int,
    dtype: torch.dtype,
    max_block_size: int,
    hardware: PotrfHardware,
    work_slots: int = 2,
) -> List[int]:
    """Block sizes for ``parallel_potrf`` that minimize an estimate of its run time.

    Few large blocks leave GPUs idle while they wait for each other; many small ones make the host thread, which
    enqueues every tile operation, the bottleneck, and with fast GPUs and slow links the copies too. The estimate
    weighs both from the speed of the hardware (``measure_potrf_hardware``). In sweeps on 2-4 A100s
    (n=25000-100000, both data types), its picks that were among the block counts tried ran within 6% of the
    fastest one, and mostly were the fastest.

    The number of blocks is a multiple of ``num_devices`` (fewer if ``n`` is smaller), and no block is larger than
    ``max_block_size``.
    """
    G = max(1, min(num_devices, n))
    elem_size = sizeof_dtype(dtype)
    T = G * math.ceil(math.ceil(n / max_block_size) / G)
    best_T, best_time = T, _estimate_time(n, T, G, elem_size, hardware, work_slots)
    while T + G <= n:
        T += G
        t = _estimate_time(n, T, G, elem_size, hardware, work_slots)
        if t < best_time:
            best_T, best_time = T, t
        elif t > 1.5 * best_time:  # host time grows as T^3: no better block count further on
            break
    return calc_block_sizes(max_block_size, G, n, best_T)


def _round_log(x: float, steps_per_octave: int = 4) -> float:
    return 2 ** (round(steps_per_octave * math.log2(x)) / steps_per_octave)


@functools.lru_cache(maxsize=None)
def measure_potrf_hardware(devices: Tuple[int, ...], dtype: torch.dtype, size: int = 4096) -> PotrfHardware:
    """Measures the GEMM throughput and the host-GPU bandwidth of ``devices``, in about 0.1s.

    The slowest GPU counts. Copies run on every GPU in both directions at once, as during the factorization. Each
    GPU needs three ``size x size`` buffers, and the host a pinned buffer of 64MB. Results are cached, and rounded
    to steps of 2^(1/4) (19%) so that timing noise seldom changes the block sizes chosen from them.
    """
    reps = 3
    devs = [torch.device("cuda", d) for d in devices]
    copy_numel = min(size * size, 2**25 // sizeof_dtype(dtype))  # 32MB per copy
    host = torch.empty(2 * copy_numel, dtype=dtype, pin_memory=True)
    # a generator of our own, to leave the global random state alone
    gens = [torch.Generator(d).manual_seed(0) for d in devs]
    bufs = [torch.randn(3, size, size, dtype=dtype, device=d, generator=g) for d, g in zip(devs, gens)]
    copy_streams = [(torch.cuda.Stream(d), torch.cuda.Stream(d)) for d in devs]

    def timed(enqueue) -> float:
        enqueue()  # warm-up
        for d in devs:
            torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        for _ in range(reps):
            enqueue()
        for d in devs:
            torch.cuda.synchronize(d)
        return (time.perf_counter() - t0) / reps

    def gemms():
        for d, (a, b, c) in zip(devs, bufs):
            with torch.cuda.device(d):
                torch.mm(a, b, out=c)

    def copies():
        for d, (a, _, c), (h2d, d2h) in zip(devs, bufs, copy_streams):
            with torch.cuda.device(d):
                with torch.cuda.stream(h2d):
                    a.view(-1)[:copy_numel].copy_(host[:copy_numel], non_blocking=True)
                with torch.cuda.stream(d2h):
                    host[copy_numel:].copy_(c.view(-1)[:copy_numel], non_blocking=True)

    gemm_time = timed(gemms)
    copy_time = timed(copies)
    return PotrfHardware(
        gemm_flops=_round_log(2 * size**3 / gemm_time),
        copy_bandwidth=_round_log(copy_numel * sizeof_dtype(dtype) / copy_time),
    )


# ---------------------------------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------------------------------


def potrf_max_block_size(n: int, avail_elements: float, work_slots: int) -> int:
    """Largest block size whose GPU buffers fit in ``avail_elements`` elements (per GPU).

    Each GPU holds two columns of ``ceil(n / bs)`` tiles, ``work_slots`` work tiles and two scratch tiles:
    ``bs^2 * (2 * ceil(n / bs) + work_slots + 2) <= 2 * n * bs + (work_slots + 4) * bs^2 <= avail_elements``.
    """
    c = work_slots + 4
    return int((math.sqrt(4 * n**2 + 4 * c * avail_elements) - 2 * n) / (2 * c))


def parallel_potrf(
    A: torch.Tensor,
    block_sizes: Sequence[int],
    devices: Sequence[int],
    *,
    work_slots: int = 2,
    stream_mode: str = "full",
) -> torch.Tensor:
    """In-place Cholesky factorization of the lower triangle of a host matrix, on one or more GPUs.

    On exit, the lower triangle (diagonal included) of ``A`` holds ``L`` with ``L @ L.T`` equal to the symmetric
    matrix whose lower triangle was in ``A``. The strict upper triangle is neither read nor written.

    Parameters
    ----------
    A
        Square float32/float64 CPU tensor in column-major (Fortran) order. It should be in pinned memory, otherwise
        copies do not overlap with computation.
    block_sizes
        Sizes of the tiles along each dimension; they must sum to ``A.shape[0]``. Block-rows are dealt to the devices
        back and forth (``devices[0], devices[1], ..., devices[-1], devices[-1], ..., devices[0], devices[0], ...``).
        Each GPU needs ``2 * len(block_sizes) + work_slots + 2`` tiles of
        ``max(block_sizes) ** 2`` elements. ``choose_block_sizes`` picks fast ones.
    devices
        CUDA device indices.
    work_slots
        Number of GPU buffers used to stream trailing-update tiles (``>= 1``). More slots let loads run further
        ahead of computation.
    stream_mode
        ``"single"``, ``"copy"`` or ``"full"``; see ``_stream_roles``.

    Returns
    -------
    A
        The same tensor, overwritten.
    """
    if cudart is None:
        raise ImportError(
            "parallel_potrf needs the cuda-python package: `pip install cuda-python`, choosing the major version "
            "that matches your CUDA driver (e.g. 'cuda-python>=12,<13' for CUDA 12)."
        )
    n = A.shape[0]
    if A.dim() != 2 or A.shape[1] != n:
        raise ValueError(f"A must be a square matrix, found shape {tuple(A.shape)}.")
    if A.device.type != "cpu":
        raise ValueError("A must be a CPU tensor (use the in-core factorization for CUDA tensors).")
    if A.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"A must be float32 or float64, found {A.dtype}.")
    if n > 1 and A.stride(0) != 1:
        raise ValueError(f"A must be column-major (Fortran order), found strides {A.stride()}.")
    if sum(block_sizes) != n or any(b <= 0 for b in block_sizes):
        raise ValueError(f"block_sizes must be positive and sum to {n}.")
    if len(devices) == 0:
        raise ValueError("At least one device is needed.")
    if work_slots < 1:
        raise ValueError("work_slots must be at least 1.")
    if not A.is_pinned():
        warnings.warn("A is not in pinned memory: host-device copies will not overlap with computation.")

    rt = _CudaRuntime(devices, stream_mode)
    try:
        _potrf_schedule(A, block_sizes, rt, work_slots)
    except BaseException:
        rt.finish()  # queued work may still use the GPU buffers: let it end before they are freed
        raise
    return A


def parallel_potrf_runner(
    A: torch.Tensor,
    opt: CholeskyOptions,
    gpu_info,
    *,
    min_blocks: int | None = None,
    work_slots: int = 2,
    stream_mode: str = "full",
    hardware: PotrfHardware | None = None,
) -> torch.Tensor:
    """Drop-in replacement for ``ooc_potrf._parallel_potrf_runner``.

    Lower Cholesky of a Fortran-ordered matrix A

    The largest block size is set by the free memory of the GPUs (``actual_free_mem`` of each entry of
    ``gpu_info``). Within that limit, ``choose_block_sizes`` picks the number of blocks, from the speed of the GPUs:
    ``hardware``, or else ``measure_potrf_hardware`` (about 0.1s, once per process for given devices and data type).
    With ``min_blocks``, the blocks are instead the largest that fit, at least ``min_blocks`` of them.
    """
    n = A.shape[0]
    devices = [g.Id for g in gpu_info]
    avail = min(g.actual_free_mem for g in gpu_info) / sizeof_dtype(A.dtype)
    max_block_size = potrf_max_block_size(n, avail, work_slots)
    if max_block_size < 1:
        raise RuntimeError(
            f"Cannot run parallel POTRF with minimum available memory of {avail * sizeof_dtype(A.dtype) / 2**20:.2f}MB"
        )
    if min_blocks is not None:
        block_sizes = calc_block_sizes(max_block_size, len(devices), n, min_blocks)
    else:
        if hardware is None:
            hardware = measure_potrf_hardware(tuple(devices), A.dtype, min(4096, max_block_size))
        block_sizes = choose_block_sizes(n, len(devices), A.dtype, max_block_size, hardware, work_slots)
    return parallel_potrf(
        A,
        block_sizes,
        devices,
        work_slots=work_slots,
        stream_mode=stream_mode,
    )
