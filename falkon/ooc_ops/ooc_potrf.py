"""Multi-GPU, out-of-core Cholesky factorization written with PyTorch operations."""

import dataclasses
import functools
import itertools
import math
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import torch
from torch.profiler import record_function

from falkon import la_helpers
from falkon.options import FalkonOptions
from falkon.utils.device_copy import copy, copy_to_device, copy_to_host
from falkon.utils.devices import DeviceInfo, get_device_info
from falkon.utils.helpers import sizeof_dtype, solve_quad
from falkon.utils.tensor_helpers import copy_same_stride, create_fortran, is_f_contig

from .ooc_utils import calc_block_sizes

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    try:
        from cuda import cudart  # cuda-python < 12.6
    except ImportError:
        warnings.warn(
            "No CUDART bindings were found. This will likely raise errors downstream. "
            "Please install falkon's CUDA extra matching your PyTorch build, e.g. `pip install falkon[cu12]`."
        )
        cudart = None  # parallel_potrf raises; the schedule can still be imported and tested on CPU

try:
    from nvmath.bindings import cublas, cusolverDn
except ImportError:
    cublas = cusolverDn = None  # ic_potrf and ooc_potrf raise

__all__ = (
    "ic_potrf",
    "ooc_potrf",
    "gpu_cholesky",
    "measure_potrf_hardware",
    "MeasuredHardware",
)

# Every stream the schedule uses has a role.
# one host-to-device and one device-to-host stream and one compute stream in both
# "bulk" and "critical" (high-priority) modes.
_ROLES = ("crit", "bulk", "h2d_crit", "h2d_bulk", "d2h_crit", "d2h_bulk")


_cusolver_handles = threading.local()


def _current_solver_handle() -> int:
    """cuSOLVER handle for the current device, bound to the current stream.

    Uses PyTorch's own handle (``torch.cuda.current_solver_handle``, added in PyTorch 2.13) when available. On older
    versions, falls back to handles created here: one per device and thread, since a handle is bound to one stream at
    a time. They are never destroyed, like PyTorch's.
    """
    if hasattr(torch.cuda, "current_solver_handle"):
        return torch.cuda.current_solver_handle()
    device = torch.cuda.current_device()
    handles = _cusolver_handles.__dict__.setdefault("by_device", {})
    if device not in handles:
        handles[device] = cusolverDn.create()
    handle = handles[device]
    cusolverDn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
    return handle


# cuBLAS / cuSOLVER enum values
_FILL_MODE_LOWER = 0
_OP_N = 0
_POINTER_MODE_HOST = 0
# Host scalars for cuBLAS calls in host pointer mode (read before the call returns)
_MINUS_ONE = {torch.float32: np.array(-1.0, dtype=np.float32), torch.float64: np.array(-1.0, dtype=np.float64)}
_ONE = {torch.float32: np.array(1.0, dtype=np.float32), torch.float64: np.array(1.0, dtype=np.float64)}


class _CudaRuntime:
    def __init__(self, devices: Sequence[int]):
        self.devices = [torch.device("cuda", d) for d in devices]
        self._roles = []
        for dev in self.devices:
            with torch.cuda.device(dev):
                roles = {r: torch.cuda.Stream(priority=0) for r in _ROLES}
                roles["crit"] = torch.cuda.Stream(priority=-1)
                current = torch.cuda.current_stream()
                for s in set(roles.values()):
                    s.wait_stream(current)  # start after the work already queued on this device
            self._roles.append(roles)

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    def streams(self, d: int) -> dict[str, torch.cuda.Stream]:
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
        """Asynchronous 2D copy between matrices that are both column-major or both row-major (any leading
        dimension), on ``stream``."""
        # The copies run on the current stream, and cudaMemcpy2DAsync needs the stream's device to be current
        with torch.cuda.stream(stream), torch.cuda.device(self.devices[d]):
            if src.is_cuda and not dst.is_cuda:
                copy_to_host(dst.shape[0], dst.shape[1], src, 0, 0, dst, 0, 0, non_blocking=True)
            else:  # host to device, or device to device
                copy_to_device(dst.shape[0], dst.shape[1], src, 0, 0, dst, 0, 0, non_blocking=True)

    def finish(self) -> None:
        for roles in self._roles:
            for s in set(roles.values()):
                s.synchronize()


# Tile kernels. They run inside ``_CudaRuntime.launch``, so on the right device and stream. Tiles are column-major.
# The tests replace ``_potrf_workspace_size``, ``_potrf_tile`` and ``_syrk_tile`` with PyTorch versions to run the
# schedule on CPU.


def _potrf_workspace_size(tile: torch.Tensor, sizes: Sequence[int]) -> int:
    """Number of elements of cuSOLVER workspace needed by ``_potrf_tile`` on tiles of any of the given sizes.
    ``tile`` is any GPU tensor of the right dtype: only its address is passed to cuSOLVER, which does not read it."""
    bufsize = cusolverDn.spotrf_buffer_size if tile.dtype == torch.float32 else cusolverDn.dpotrf_buffer_size
    with torch.cuda.device(tile.device):
        handle = _current_solver_handle()
        return max(bufsize(handle, _FILL_MODE_LOWER, b, tile.data_ptr(), b) for b in set(sizes))


def _potrf_tile(t: torch.Tensor, workspace: torch.Tensor) -> torch.Tensor:
    """Cholesky factorization of the lower triangle of ``t``, in place. The strict upper triangle is neither read nor
    written. Returns cuSOLVER's ``info`` (a 0-d device tensor), without synchronizing."""
    potrf = cusolverDn.spotrf if t.dtype == torch.float32 else cusolverDn.dpotrf
    info = torch.empty((), dtype=torch.int32, device=t.device)
    potrf(
        _current_solver_handle(),
        _FILL_MODE_LOWER,
        t.shape[0],
        t.data_ptr(),
        t.stride(1),
        workspace.data_ptr(),
        workspace.numel(),
        info.data_ptr(),
    )
    return info


def _syrk_tile(t: torch.Tensor, L: torch.Tensor) -> None:
    """``t -= L @ L.T`` on the lower triangle of ``t``, in place. The strict upper triangle is not touched."""
    syrk = cublas.ssyrk if t.dtype == torch.float32 else cublas.dsyrk
    handle = torch.cuda.current_blas_handle()  # bound to the current stream
    prev_mode = cublas.get_pointer_mode(handle)
    if prev_mode != _POINTER_MODE_HOST:
        cublas.set_pointer_mode(handle, _POINTER_MODE_HOST)
    try:
        syrk(
            handle,
            _FILL_MODE_LOWER,
            _OP_N,
            t.shape[0],
            L.shape[1],
            _MINUS_ONE[t.dtype].ctypes.data,
            L.data_ptr(),
            L.stride(1),
            _ONE[t.dtype].ctypes.data,
            t.data_ptr(),
            t.stride(1),
        )
    finally:
        if prev_mode != _POINTER_MODE_HOST:
            cublas.set_pointer_mode(handle, prev_mode)


def _trsm_tile(t: torch.Tensor, Lii: torch.Tensor) -> None:
    # t <- t @ Lii^-T. Only the lower triangle of Lii is referenced.
    torch.linalg.solve_triangular(Lii.mT, t, upper=True, left=False, out=t)


def _gemm_tile(t: torch.Tensor, Lb: torch.Tensor, Ly: torch.Tensor) -> None:
    # t <- t - Lb @ Ly^T
    t.addmm_(Lb, Ly.mT, alpha=-1)


# ---------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------


def _block_owners(num_blocks: int, num_devices: int) -> list[int]:
    """GPU owning each block-row, dealt back and forth: ``0, 1, ..., G-1, G-1, ..., 1, 0, 0, 1, ...``.

    Row ``b`` receives about ``b^2 / 2`` tile updates, so with ``b % G`` the last GPU of every round of ``G`` rows
    gets the most work, and the differences add up: with 4 GPUs and 4 rows each, the busiest GPU does 29% more than
    the average. Reversing every other round cancels them out (8% in the same case).
    """
    G = num_devices
    return [b % G if (b // G) % 2 == 0 else G - 1 - b % G for b in range(num_blocks)]


class PotrfGPUState:
    """Per-GPU state of the schedule."""

    def __init__(self, rt: _CudaRuntime, dev: int, block_sizes: Sequence[int], work_slots: int, dtype: torch.dtype):
        k = len(block_sizes)
        b = max(block_sizes)
        tile_numel = b * b
        self.dev = dev
        self.streams = rt.streams(dev)
        # Two buffers of k tiles: column j of the factorization lives in buffer j % 2, tile (y, j) in slot y.
        self.cols = [
            rt.alloc(dev, k * tile_numel, dtype),
            rt.alloc(dev, k * tile_numel, dtype),
        ]
        # Ring of buffers for the trailing-update tiles that are not kept on the GPU.
        self.work = rt.alloc(dev, work_slots * tile_numel, dtype)
        self.work_free: list[Any] = [None] * work_slots  # event after which a work slot may be overwritten
        self.next_slot = 0
        # cuSOLVER workspace. Only the "crit" stream factorizes tiles, so one is enough.
        self.potrf_ws = rt.alloc(dev, max(1, _potrf_workspace_size(self.cols[0], block_sizes)), dtype)
        self.ready: dict[tuple[int, int], Any] = {}  # (y, j) -> event after which tile (y, j) is valid on the GPU
        self.col_free: dict[int, list] = {}  # j -> events after which column j's buffer is no longer used

    def s(self, role: str):
        return self.streams[role]


@torch.no_grad()
def _potrf_schedule(A: torch.Tensor, block_sizes: Sequence[int], rt: _CudaRuntime, work_slots: int) -> None:
    """
    Algorithm
    ---------
    Right-looking tiled Cholesky with one step of look-ahead. Each block-row is owned by one GPU, which performs every
    update of the tiles in that row. Rows are dealt to the GPUs back and forth (see ``_block_owners``), which
    balances the work better than the C++ kernel's ``b % num_gpus``. At step ``i``:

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
    workspace included, is allocated up front and reused only after events say its previous contents are no longer
    needed: memory use does not grow with the amount of queued work, and the caching allocator never has to free memory
    (``cudaFree`` synchronizes the device). Every event is recorded before anything waits on it,
    and the enqueue order is a valid sequential order of the algorithm, so the schedule cannot deadlock.
    """
    tot_tiles = len(block_sizes)
    G = min(rt.num_devices, tot_tiles)  # extra GPUs would have no rows
    starts = [0, *itertools.accumulate(block_sizes)]
    tile_numel = max(block_sizes) ** 2
    owner = _block_owners(tot_tiles, G)
    rows = [[b for b in range(tot_tiles) if owner[b] == d] for d in range(G)]
    devs = [PotrfGPUState(rt, d, block_sizes, work_slots, A.dtype) for d in range(G)]
    infos: list = []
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

    def wait_all(dev: PotrfGPUState, role: str, events: Sequence[torch.cuda.Event]):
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

    def compute(dev: PotrfGPUState, role: str, name: str, fn, *deps: torch.cuda.Event) -> torch.cuda.Event:
        wait_all(dev, role, deps)
        with record_function(name):
            rt.launch(dev.dev, dev.s(role), fn)
        return rt.record(dev.s(role))

    def potrf(dev: PotrfGPUState, i: int):
        t = col_tile(dev, i, i)

        def fn():
            infos.append((i, _potrf_tile(t, dev.potrf_ws)))

        dev.ready[(i, i)] = ev = compute(dev, "crit", f"potrf {i}", fn, dev.ready[(i, i)])
        store(dev, "d2h_crit", t, ev, i, i)

    def trailing_update(
        dev: PotrfGPUState, role: str, t: torch.Tensor, t_ready: torch.cuda.Event, b: int, y: int, i: int
    ) -> torch.cuda.Event:
        """t -= L[b, i] @ L[y, i]^T"""
        if b == y:
            fn = functools.partial(_syrk_tile, t, col_tile(dev, b, i))
        else:
            fn = functools.partial(_gemm_tile, t, col_tile(dev, b, i), col_tile(dev, y, i))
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
                dev.ready[(b, i + 1)] = trailing_update(dev, "crit", col_tile(dev, b, i + 1), ld, b, i + 1, i)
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
                    ev = trailing_update(dev, "bulk", t, ld, b, y, i)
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
class MeasuredHardware:
    """Speed of each GPU, for one data type.

    gemm_flops
        Throughput of a large matrix product (flop/s).
    copy_bandwidth
        Host-GPU bandwidth in each direction while every GPU copies both ways at once (bytes/s). GPUs share PCIe
        switches and host memory, so this is often well below the bandwidth of a lone copy.
    """

    gemm_flops: float
    copy_bandwidth: float


def dispatch_potrf(
    chol_placement: Literal["auto", "ic", "ooc"],
    input_device: torch.device,
    n: int,
    gpu_info: list[DeviceInfo],
    dtype: torch.dtype,
    measure_hardware: bool,
    work_slots: int = 2,
) -> list[int] | int:
    """
    1. Choose In-Core vs. OOC
    2. Choose OOC tile sizes
        2.1. If hardware is measured, then run simulation
        2.2. Otherwise use a fixed tile size e.g. 5k
    """
    num_devices = len(gpu_info)
    el_size = sizeof_dtype(dtype)
    avail_mem = min(g.actual_free_mem for g in gpu_info) / el_size  # type: ignore

    # 1. IC or OOC
    if input_device.type == "cuda":
        if chol_placement == "ooc":
            warnings.warn(
                f"Cannot run out of core Cholesky on matrix on device '{input_device}'. "
                "Use ``chol_placement=auto`` to suppress this warning."
            )
        return input_device.index
    if num_devices == 1 and avail_mem > n**2 and chol_placement != "ooc":
        return max(gpu_info, key=lambda g: g.actual_free_mem).Id  # type: ignore
    if chol_placement == "ic":
        return max(gpu_info, key=lambda g: g.actual_free_mem).Id  # type: ignore
    # 2. OOC tile size
    # Max OOC block size: each GPU holds 2 full columns and `work_slots` work tiles (plus a small cuSOLVER workspace).
    max_block_size = int(solve_quad(a=work_slots, b=2 * n, c=-avail_mem))
    if max_block_size < 1:
        raise RuntimeError(
            f"Cannot run parallel POTRF with minimum " f"available memory of {avail_mem * el_size / 2**20:.2f}MB"
        )
    if measure_hardware:
        hardware = measure_potrf_hardware(
            tuple(range(torch.cuda.device_count())), dtype=dtype, size=min(4096, max_block_size)
        )
        return timed_block_sizes(n, num_devices, dtype, max_block_size, hardware, work_slots)
    else:
        default_block_size = 5000
        min_num_blocks = int(math.ceil(n / default_block_size))
        return calc_block_sizes(max_block_size, num_devices, n, min_num_blocks)


def timed_block_sizes(
    n: int,
    num_devices: int,
    dtype: torch.dtype,
    max_block_size: int,
    hw: MeasuredHardware,
    work_slots: int = 2,
) -> list[int]:
    """Block sizes for ``parallel_potrf`` that minimize an estimate of its run time.

    Few large blocks leave GPUs idle while they wait for each other; many small ones make the host thread, which
    enqueues every tile operation, the bottleneck, and with fast GPUs and slow links the copies too. The estimate
    weighs both from the speed of the hardware (``measure_potrf_hardware``). In sweeps on 2-4 A100s
    (n=25000-100000, both data types), its picks that were among the block counts tried ran within 6% of the
    fastest one, and mostly were the fastest.

    The number of blocks is a multiple of ``num_devices`` (fewer if ``n`` is smaller), and no block is larger than
    ``max_block_size``.
    """
    num_devices = max(1, min(num_devices, n))
    elem_size = sizeof_dtype(dtype)
    # Costs measured in a profile of parallel_potrf on A100s (n=50000, float32, 2 GPUs, tiles of 6250).
    trsm_speed = 0.63  # TRSM flop rate relative to GEMM
    potrf_speed = 0.37  # POTRF flop rate relative to GEMM
    gpu_latency = 10e-6  # added to every kernel and copy
    host_tile = 260e-6  # host time to enqueue the load, update and store of a trailing tile
    host_op = 100e-6  # host time to enqueue any other tile operation
    # The host enqueues work while the GPUs run, but not always far enough ahead: this fraction of the shorter of the
    # two times adds to the longer one (fitted to the A100 runs).
    host_gpu_exposed = 0.5

    def _estimate_time(n: int, T: int):
        G = min(num_devices, T)
        b = n / T
        copy = b * b * elem_size / hw.copy_bandwidth + gpu_latency
        gemm = 2 * b**3 / hw.gemm_flops + gpu_latency  # SYRK too (an overestimate: it is half a product)
        trsm = b**3 / (hw.gemm_flops * trsm_speed) + gpu_latency
        potrf = b**3 / 3 / (hw.gemm_flops * potrf_speed) + gpu_latency
        # A work slot is reused once its load, update and store are done: with few slots they do not overlap fully.
        ring = max(gemm, copy, (2 * copy + gemm) / work_slots)
        host_trsm = host_op + gpu_latency * math.ceil(b / 64)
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
                host_time += updates * host_tile + len(mine) * host_trsm + fetched * host_op
            gpu_time += step
        return max(gpu_time, host_time) + host_gpu_exposed * min(gpu_time, host_time)

    n_blk = num_devices * math.ceil(math.ceil(n / max_block_size) / num_devices)
    best_n_blk = n_blk
    best_time = _estimate_time(n, best_n_blk)
    while n_blk + num_devices <= n:
        n_blk += num_devices
        t = _estimate_time(n, n_blk)
        if t < best_time:
            best_n_blk, best_time = n_blk, t
        elif t > 1.5 * best_time:  # host time grows as T^3: no better block count further on
            break
    return calc_block_sizes(max_block_size, num_devices, n, best_n_blk)


def _round_log(x: float, steps_per_octave: int = 4) -> float:
    return 2 ** (round(steps_per_octave * math.log2(x)) / steps_per_octave)


@functools.cache
def measure_potrf_hardware(devices: tuple[int, ...], dtype: torch.dtype, size: int = 4096) -> MeasuredHardware:
    """Measures the GEMM throughput and the host-GPU bandwidth of ``devices``, in about 0.1s.

    The slowest GPU counts. Copies run on every GPU in both directions at once, as during the factorization. Each
    GPU needs three ``size x size`` buffers, and the host a pinned buffer of 64MB. Results are cached, and rounded
    to steps of 2^(1/4) (19%) so that timing noise seldom changes the block sizes chosen from them.
    """
    reps = 3
    devs = [torch.device("cuda", d) for d in devices]
    copy_numel = min(size * size, 2**25 // sizeof_dtype(dtype))  # 32MB per copy
    host = torch.empty(2 * copy_numel, dtype=dtype, pin_memory=True)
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
    return MeasuredHardware(
        gemm_flops=_round_log(2 * size**3 / gemm_time),
        copy_bandwidth=_round_log(copy_numel * sizeof_dtype(dtype) / copy_time),
    )


# ---------------------------------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------------------------------


def ooc_potrf(
    A: torch.Tensor,
    block_sizes: Sequence[int],
    devices: Sequence[int],
    *,
    work_slots: int = 2,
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
        Each GPU needs ``2 * len(block_sizes) + work_slots`` tiles of
        ``max(block_sizes) ** 2`` elements. ``choose_block_sizes`` picks fast ones.
    devices
        CUDA device indices.
    work_slots
        Number of GPU buffers used to stream trailing-update tiles (``>= 1``). More slots let loads run further
        ahead of computation.

    Returns
    -------
    A
        The same tensor, overwritten.
    """
    if cudart is None or cusolverDn is None:
        raise ImportError(
            "Out-of-core GPU Cholesky needs the cuda-bindings and nvmath-python packages. Install them with "
            "falkon's CUDA extra matching your PyTorch build, e.g. `pip install falkon[cu12]` for CUDA 12."
        )
    n = A.shape[0]
    if A.device.type != "cpu":
        raise ValueError("A must be a CPU tensor (use the in-core factorization for CUDA tensors).")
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

    rt = _CudaRuntime(devices)
    try:
        _potrf_schedule(A, block_sizes, rt, work_slots)
    except BaseException:
        rt.finish()  # queued work may still use the GPU buffers: let it end before they are freed
        raise
    return A


def ic_potrf(A: torch.Tensor, upper: bool, device: int):
    """Cholesky factorization of matrix `A` on the GPU

    Uses the cuSOLVER library (through the ``nvmath-python`` bindings) for the POTRF function.

    Parameters:
    -----------
    A : [n, n] CPU or GPU array (column-contiguous)
        The (positive definite) matrix which should be factorized
    upper : bool
        Whether we need to factorize the upper of lower portion of `A`. The other side
        of the matrix will not be touched.
    device : int
        The GPU device on which to run the factorization

    Returns:
    --------
    A : [n, n] CPU or GPU array (column-contiguous)
        The factorization of A which overwrites the upper (or lower) triangular part
        of the matrix A. This is not a copy of the original matrix.
    """
    if cusolverDn is None:
        raise ImportError(
            "In-core GPU Cholesky needs the nvmath-python package. Install it with falkon's CUDA extra "
            "matching your PyTorch build, e.g. `pip install falkon[cu12]` for CUDA 12."
        )
    if not is_f_contig(A):
        raise RuntimeError("Cholesky input must be F-contiguous")
    if A.dtype == torch.float32:
        potrf_buffer_size, potrf = cusolverDn.spotrf_buffer_size, cusolverDn.spotrf
    elif A.dtype == torch.float64:
        potrf_buffer_size, potrf = cusolverDn.dpotrf_buffer_size, cusolverDn.dpotrf
    else:
        raise TypeError(f"Cholesky is only implemented for float32 and float64 inputs, found {A.dtype}.")

    n = A.shape[0]
    if n == 0:
        return A
    uplo = 1 if upper else 0  # CUBLAS_FILL_MODE_UPPER / CUBLAS_FILL_MODE_LOWER

    tc_device = torch.device(f"cuda:{device}")
    tc_stream = torch.cuda.current_stream(tc_device)
    with torch.cuda.device(tc_device), torch.cuda.stream(tc_stream):
        if A.is_cuda:
            Agpu = A
        else:
            Agpu = create_fortran((n, n), dtype=A.dtype, device=tc_device)
            copy(A, Agpu, non_blocking=True)

        handle = _current_solver_handle()

        # Allocate workspace and info buffers
        lwork = potrf_buffer_size(handle, uplo, n, Agpu.data_ptr(), n)
        workspace = torch.empty(size=(max(lwork, 1),), dtype=A.dtype, device=tc_device)
        dev_info = torch.zeros((), dtype=torch.int32, device=tc_device)

        potrf(handle, uplo, n, Agpu.data_ptr(), n, workspace.data_ptr(), lwork, dev_info.data_ptr())
        info = int(dev_info)  # synchronizes the stream
        if info < 0:
            raise RuntimeError(f"cuSOLVER potrf: parameter {-info} is invalid.")
        if info > 0:
            raise RuntimeError(
                f"Cholesky decomposition failed: the leading minor of order {info} is not positive definite."
            )

        if not A.is_cuda:  # Copy back to CPU
            copy(Agpu, A, non_blocking=True)
            del Agpu
        del workspace, dev_info
        tc_stream.synchronize()
    return A


def gpu_cholesky(
    A: torch.Tensor,
    upper: bool,
    clean: bool,
    overwrite: bool,
    opt: FalkonOptions,
) -> torch.Tensor:
    """Cholesky decomposition of square matrix ``A`` with GPU computations

    This function dispatches to the standard cuSolver interface when ``A`` is already
    on the GPU, or when it is small enough to fit in GPU memory. Otherwise it dispatches
    to a **out-of-core** algorithm which allows to complete the decomposition even if
    ``A`` does not entirely fit on the GPU.
    The optional parameters allow to perform an **in-place** decomposition where the
    result is stored in the same memory as the input ``A`` itself.

    Parameters
    -----------
    A : torch.Tensor
        2D positive-definite matrix of size (n x n) that will be factorized as
        ``A = U.T @ U`` (if `upper` is True) or ``A = L @ L.T`` if `upper`
        is False.
    upper : bool
        Whether the triangle which should be factorized is the upper or lower of `A`.
    clean : bool
        Whether the "other" triangle of the output matrix (the one that
        does not contain the factorization) will be filled with zeros or
        not.
    overwrite : bool
        Whether to overwrite matrix A or to output the result in a new
        buffer.
    opt : FalkonOptions
        Options forwarded for block calculation, and other knobs in the out-of-core
        parallel POTRF implementation. Useful options are the ones defined in
        :class:`~falkon.options.CholeskyOptions` .

    Notes
    ------
    The factorization will always be the 'lower' version of the factorization
    which could however end up on the upper-triangular part of the matrix
    in case A is not Fortran contiguous to begin with.
    Note that the out-of-core algorithm only works for *lower* decompositions on
    Fortran-contiguous inputs (or equivalently upper decompositions for
    C-contiguous inputs). Otherwise the function will raise an error.
    """
    # Shape / device checks
    n = A.shape[0]
    if A.dim() != 2 or A.shape[1] != n:
        raise ValueError(f"A must be a square matrix, found shape {tuple(A.shape)}.")
    # Handle 'overwrite' option immediately so that its usage is reflected in memory
    # availability (in case A is on GPU).
    if not overwrite:
        # We could change the stride to be more favorable to the POTRF requirements
        # but it gets complicated. We leave such decisions to the user!
        A = copy_same_stride(A, pin_memory=True)
    # Handle contiguity. We want A is always in f_order.
    transposed = False
    if not is_f_contig(A):
        A = A.T
        upper = not upper
        transposed = True

    # Determine GPU free RAM
    gpu_info = [v for k, v in get_device_info(opt).items() if k >= 0]
    for g in gpu_info:
        slack = 0.95
        g.actual_free_mem = max(0, min((g.free_memory - 300 * 2**20) * slack, opt.max_gpu_mem * slack))  # type: ignore

    # Decide which version of the algo we run: can be in-core or parallel.
    dispatch_out = dispatch_potrf(
        chol_placement=opt.chol_placement,
        input_device=A.device,
        n=A.shape[0],
        gpu_info=gpu_info,
        dtype=A.dtype,
        measure_hardware=opt.measure_hw,
        work_slots=2,
    )
    if isinstance(dispatch_out, int):
        if opt.debug:
            print("Using in-core POTRF")
        ic_potrf(A, upper, device=dispatch_out)
    else:
        if opt.debug:
            print("Using parallel POTRF")
        if upper:
            raise ValueError(
                "CUDA out-of-core Cholesky factorization only implemented on the "
                "lower triangle for Fortran-ordered matrices (or on the upper "
                "triangle for C-ordered matrices)"
            )
        ooc_potrf(
            A,
            block_sizes=dispatch_out,
            devices=[g.Id for g in gpu_info],
            work_slots=2,
        )

    # Perform cleaning of the 'other side' of the matrix
    if clean:
        la_helpers.zero_triang(A, upper=not upper)
    # Undo previous matrix transformations
    if transposed:
        A = A.T

    return A
