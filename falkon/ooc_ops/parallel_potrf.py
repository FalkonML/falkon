"""Multi-GPU, out-of-core Cholesky factorization written with PyTorch operations.

This is an alternative to the C++/CUDA ``falkon::parallel_potrf`` kernel. The matrix lives in host memory and is
factorized in place, tile by tile, on one or more GPUs. Only the lower triangle is read and written, so the strict
upper triangle may hold unrelated data (the Falkon preconditioner stores a second factor there).

Algorithm
---------
Right-looking tiled Cholesky with one step of look-ahead. Block-row ``b`` is owned by GPU ``b % num_gpus``, which
performs every update of the tiles in that row (the same distribution as the C++ kernel). At step ``i``:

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
on the GPUs, never on the host, so the host can enqueue the whole factorization ahead of the GPUs. GPU memory is
preallocated, and buffers are reused only after events say their previous contents are no longer needed, so memory
use does not grow with the amount of queued work. Every event is recorded before anything waits on it, and the
enqueue order is a valid sequential order of the algorithm, so the schedule cannot deadlock.

Host-device tile copies are strided 2D copies (``cudaMemcpy2DAsync``), which PyTorch does not offer asynchronously.
They go through ``cuda-python`` (default), the Falkon C++ extension, or ``Tensor.copy_`` (blocking, for comparison).
"""

import functools
import itertools
import math
import warnings
from typing import Any, Callable, Dict, List, Sequence

import torch

from falkon.options import CholeskyOptions
from falkon.utils.helpers import sizeof_dtype

from .ooc_utils import calc_block_sizes

__all__ = ("parallel_potrf", "parallel_potrf_runner", "potrf_max_block_size", "STREAM_MODES", "COPY_BACKENDS")

# Every stream the schedule uses has a role. Depending on the stream mode, roles share streams:
#  - "single": one stream per GPU (no overlap; a baseline).
#  - "copy":   one compute stream, one host-to-device and one device-to-host stream per GPU.
#  - "full":   like "copy", but the critical path (POTRF, TRSM, look-ahead) gets its own high-priority compute
#              stream and its own copy streams, so it is not queued behind the bulk of the trailing update.
_ROLES = ("crit", "bulk", "h2d_crit", "h2d_bulk", "d2h_crit", "d2h_bulk")
STREAM_MODES = ("single", "copy", "full")
COPY_BACKENDS = ("cuda-python", "falkon", "torch")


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


# ---------------------------------------------------------------------------------------------------------------
# Host <-> device 2D copies. Both tensors are column-major 2D views (unit stride along rows).
# ---------------------------------------------------------------------------------------------------------------


def _pitch(t: torch.Tensor) -> int:
    return (t.stride(1) if t.shape[1] > 1 else t.shape[0]) * t.element_size()


def _make_cuda_python_copy():
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        try:
            from cuda import cudart  # cuda-python < 12.6
        except ImportError as e:
            raise ImportError(
                "copy_backend='cuda-python' needs the cuda-python package: `pip install cuda-python`, choosing the "
                "major version that matches your CUDA driver (e.g. 'cuda-python>=12,<13' for CUDA 12)."
            ) from e
    kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
    success = cudart.cudaError_t.cudaSuccess

    def copy(dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
        width = dst.shape[0] * dst.element_size()
        (err,) = cudart.cudaMemcpy2DAsync(
            dst.data_ptr(), _pitch(dst), src.data_ptr(), _pitch(src), width, dst.shape[1], kind, stream.cuda_stream
        )
        if err != success:
            raise RuntimeError(f"cudaMemcpy2DAsync failed with {err}")

    return copy


def _make_falkon_copy():
    from falkon.c_ext import cuda_2d_copy_async

    def copy(dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):  # the extension copies on the current stream
            cuda_2d_copy_async(
                dest_tensor=dst,
                dest_pitch=_pitch(dst),
                src_tensor=src,
                src_pitch=_pitch(src),
                width=dst.shape[0] * dst.element_size(),
                height=dst.shape[1],
            )

    return copy


def _make_torch_copy():
    def copy(dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
        # Strided host tiles go through a pageable temporary: correct, but blocks the host thread.
        with torch.cuda.stream(stream):
            dst.copy_(src, non_blocking=True)

    return copy


def _get_copy_fn(backend: str):
    makers = {"cuda-python": _make_cuda_python_copy, "falkon": _make_falkon_copy, "torch": _make_torch_copy}
    if backend not in makers:
        raise ValueError(f"Unknown copy backend {backend!r}. Valid backends: {COPY_BACKENDS}")
    return makers[backend]()


# ---------------------------------------------------------------------------------------------------------------
# Runtime: where the schedule's operations are executed. The tests use a CPU stand-in with the same interface that
# executes the queued work in random orders allowed by the dependencies, to check the synchronization logic.
# ---------------------------------------------------------------------------------------------------------------


class _Event:
    __slots__ = ("event", "stream")

    def __init__(self, event, stream):
        self.event = event
        self.stream = stream


class _CudaRuntime:
    def __init__(self, devices: Sequence[int], stream_mode: str, copy_fn):
        self.devices = [torch.device("cuda", d) for d in devices]
        self.copy_fn = copy_fn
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

    def record(self, d: int, stream) -> _Event:
        ev = torch.cuda.Event()
        ev.record(stream)
        return _Event(ev, stream)

    def wait(self, d: int, stream, ev: _Event) -> None:
        if ev.stream is not stream:  # same stream: already ordered
            stream.wait_event(ev.event)

    def copy(self, d: int, stream, dst: torch.Tensor, src: torch.Tensor) -> None:
        with torch.cuda.device(self.devices[d]):
            self.copy_fn(dst, src, stream)

    def finish(self) -> None:
        for roles in self._roles:
            for s in set(roles.values()):
                s.synchronize()


# ---------------------------------------------------------------------------------------------------------------
# Tile kernels. Tiles are column-major; only the lower triangle of diagonal tiles belongs to the factorization.
# ---------------------------------------------------------------------------------------------------------------


def _potrf_tile(t: torch.Tensor, i: int, infos: List) -> None:
    L, info = torch.linalg.cholesky_ex(t)  # reads the lower triangle only; no host sync
    t.triu_(1).add_(L)  # write the factor, keep the strict upper triangle
    infos.append((i, info))


def _trsm_tile(t: torch.Tensor, Lii: torch.Tensor) -> None:
    # t <- t @ Lii^-T. Only the lower triangle of Lii is referenced.
    torch.linalg.solve_triangular(Lii.mT, t, upper=True, left=False, out=t)


def _update_tile(t: torch.Tensor, Lb: torch.Tensor, Ly: torch.Tensor, diagonal: bool) -> None:
    if diagonal:  # SYRK: leave the strict upper triangle alone
        t.sub_(torch.mm(Lb, Lb.mT).tril_())
    else:
        t.addmm_(Lb, Ly.mT, alpha=-1)


# ---------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------


class _Device:
    """Per-GPU state of the schedule."""

    def __init__(self, rt, d: int, k: int, tile_numel: int, work_slots: int, dtype: torch.dtype):
        self.d = d
        self.streams = rt.streams(d)
        # Two buffers of k tiles: column j of the factorization lives in buffer j % 2, tile (y, j) in slot y.
        self.cols = [rt.alloc(d, k * tile_numel, dtype), rt.alloc(d, k * tile_numel, dtype)]
        # Ring of buffers for the trailing-update tiles that are not kept on the GPU.
        self.work = rt.alloc(d, work_slots * tile_numel, dtype)
        self.work_free: List[Any] = [None] * work_slots  # event after which a work slot may be overwritten
        self.next_slot = 0
        self.ready: Dict = {}  # (y, j) -> event after which tile (y, j) in the column buffer is valid
        self.col_free: Dict[int, List] = {}  # j -> events after which column j's buffer is no longer read
        self.claimed = set()  # (j, stream id): streams that already waited for column j's buffer to be free

    def s(self, role: str):
        return self.streams[role]


@torch.no_grad()
def _potrf_schedule(A: torch.Tensor, block_sizes: Sequence[int], rt, work_slots: int) -> None:
    k = len(block_sizes)
    G = rt.num_devices
    starts = [0, *itertools.accumulate(block_sizes)]
    tile_numel = max(block_sizes) ** 2
    owner = [b % G for b in range(k)]
    rows = [[b for b in range(k) if owner[b] == d] for d in range(G)]
    devs = [_Device(rt, d, k, tile_numel, work_slots, A.dtype) if rows[d] else None for d in range(G)]
    active = [dev for dev in devs if dev is not None]
    infos: List = []
    host_ready: Dict = {}  # (b, j) -> event after the latest write of tile (b, j) to host memory

    def host(b, j):
        return A[starts[b] : starts[b + 1], starts[j] : starts[j + 1]]

    def as_tile(flat, slot, b, j):  # column-major tile (b, j) in slot `slot` of a flat buffer
        r, c = block_sizes[b], block_sizes[j]
        return flat[slot * tile_numel : slot * tile_numel + r * c].view(c, r).mT

    def col_tile(dev, y, j):
        return as_tile(dev.cols[j % 2], y, y, j)

    def load(dev, role, dst, b, j):
        stream = dev.s(role)
        if (b, j) in host_ready:
            rt.wait(dev.d, stream, host_ready[(b, j)])
        rt.copy(dev.d, stream, dst, host(b, j))
        return rt.record(dev.d, stream)

    def load_col(dev, role, y, j):
        # Buffer j % 2 last held column j - 2: wait until nothing reads it any more (once per column and stream).
        stream = dev.s(role)
        if (j, id(stream)) not in dev.claimed:
            dev.claimed.add((j, id(stream)))
            for ev in dev.col_free.get(j - 2, ()):
                rt.wait(dev.d, stream, ev)
        return load(dev, role, col_tile(dev, y, j), y, j)

    def store(dev, role, src, src_ready, b, j):
        stream = dev.s(role)
        rt.wait(dev.d, stream, src_ready)
        rt.copy(dev.d, stream, host(b, j), src)
        host_ready[(b, j)] = ev = rt.record(dev.d, stream)
        return ev

    def compute(dev, role, fn, *deps):
        stream = dev.s(role)
        for ev in deps:
            rt.wait(dev.d, stream, ev)
        rt.launch(dev.d, stream, fn)
        return rt.record(dev.d, stream)

    def potrf(dev, i):
        t = col_tile(dev, i, i)
        dev.ready[(i, i)] = ev = compute(dev, "crit", functools.partial(_potrf_tile, t, i, infos), dev.ready[(i, i)])
        store(dev, "d2h_crit", t, ev, i, i)

    def update(dev, role, t, t_ready, b, y, i):  # t -= L[b, i] @ L[y, i]^T
        fn = functools.partial(_update_tile, t, col_tile(dev, b, i), col_tile(dev, y, i), b == y)
        return compute(dev, role, fn, t_ready, dev.ready[(b, i)], dev.ready[(y, i)])

    # Column 0 is loaded by the owners of its tiles; the first diagonal tile is factorized right away.
    for dev in active:
        for b in rows[dev.d]:
            dev.ready[(b, 0)] = load_col(dev, "h2d_crit", b, 0)
    potrf(devs[owner[0]], 0)

    for i in range(k - 1):
        # 1. TRSM on column i, by the owners of rows b > i. Results go to host right away: other GPUs need them.
        for dev in active:
            mine = [b for b in rows[dev.d] if b > i]
            if not mine:
                continue
            if (i, i) not in dev.ready:  # the diagonal tile was factorized on another GPU
                dev.ready[(i, i)] = load_col(dev, "h2d_crit", i, i)
            for b in mine:
                t = col_tile(dev, b, i)
                fn = functools.partial(_trsm_tile, t, col_tile(dev, i, i))
                dev.ready[(b, i)] = ev = compute(dev, "crit", fn, dev.ready[(b, i)], dev.ready[(i, i)])
                store(dev, "d2h_crit", t, ev, b, i)

        for dev in active:
            mine = [b for b in rows[dev.d] if b > i]
            if not mine:
                continue
            # 2. Fetch the tiles of column i owned by other GPUs. Tile (i + 1, i) is on the critical path.
            for y in range(i + 1, max(mine) + 1):
                if owner[y] != dev.d:
                    dev.ready[(y, i)] = load_col(dev, "h2d_crit" if y == i + 1 else "h2d_bulk", y, i)
            # 3. Look-ahead: update this GPU's tiles of column i + 1 and keep them on the GPU for the next TRSM.
            for b in mine:
                ld = load_col(dev, "h2d_crit", b, i + 1)
                dev.ready[(b, i + 1)] = update(dev, "crit", col_tile(dev, b, i + 1), ld, b, i + 1, i)
                if b == i + 1:
                    potrf(dev, i + 1)
            # 4. The rest of the trailing update, streamed through the work ring.
            for b in mine:
                for y in range(i + 2, b + 1):
                    slot = dev.next_slot
                    dev.next_slot = (slot + 1) % work_slots
                    if dev.work_free[slot] is not None:
                        rt.wait(dev.d, dev.s("h2d_bulk"), dev.work_free[slot])
                    t = as_tile(dev.work, slot, b, y)
                    ld = load(dev, "h2d_bulk", t, b, y)
                    ev = update(dev, "bulk", t, ld, b, y, i)
                    dev.work_free[slot] = store(dev, "d2h_bulk", t, ev, b, y)
            # Column i's buffer is free once this step's computations and column stores are done.
            dev.col_free[i] = [rt.record(dev.d, dev.s(role)) for role in ("crit", "bulk", "d2h_crit")]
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
# Public functions
# ---------------------------------------------------------------------------------------------------------------


def potrf_max_block_size(n: int, avail_elements: float, work_slots: int) -> int:
    """Largest block size whose GPU buffers fit in ``avail_elements`` elements (per GPU).

    Each GPU holds two columns of ``ceil(n / bs)`` tiles, ``work_slots`` work tiles and about three temporary tiles:
    ``bs^2 * (2 * ceil(n / bs) + work_slots + 3) <= 2 * n * bs + (work_slots + 5) * bs^2 <= avail_elements``.
    """
    c = work_slots + 5
    return int((math.sqrt(4 * n**2 + 4 * c * avail_elements) - 2 * n) / (2 * c))


def parallel_potrf(
    A: torch.Tensor,
    block_sizes: Sequence[int],
    devices: Sequence[int],
    *,
    work_slots: int = 2,
    stream_mode: str = "full",
    copy_backend: str = "cuda-python",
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
        Sizes of the tiles along each dimension; they must sum to ``A.shape[0]``. Block-row ``b`` is processed by
        ``devices[b % len(devices)]``. Each GPU needs about ``(2 * len(block_sizes) + work_slots + 3)`` tiles of
        ``max(block_sizes) ** 2`` elements.
    devices
        CUDA device indices.
    work_slots
        Number of GPU buffers used to stream trailing-update tiles (``>= 1``). More slots let loads run further
        ahead of computation.
    stream_mode
        ``"single"``, ``"copy"`` or ``"full"``; see ``_stream_roles``.
    copy_backend
        ``"cuda-python"``, ``"falkon"`` (the C++ extension) or ``"torch"`` (blocking; for comparison only).

    Returns
    -------
    A
        The same tensor, overwritten.
    """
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

    rt = _CudaRuntime(devices, stream_mode, _get_copy_fn(copy_backend))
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
    min_blocks: int = None,
    work_slots: int = 2,
    stream_mode: str = "full",
    copy_backend: str = "cuda-python",
) -> torch.Tensor:
    """Drop-in replacement for ``ooc_potrf._parallel_potrf_runner``.

    Chooses the block sizes from the free memory of the GPUs (``actual_free_mem`` of each entry of ``gpu_info``).
    ``min_blocks`` is the minimum number of blocks (default: ``opt.chol_par_blk_multiplier``); more blocks mean
    more parallelism between GPUs but smaller, less efficient tiles.
    """
    n = A.shape[0]
    avail = min(g.actual_free_mem for g in gpu_info) / sizeof_dtype(A.dtype)
    max_block_size = potrf_max_block_size(n, avail, work_slots)
    if max_block_size < 1:
        raise RuntimeError(
            f"Cannot run parallel POTRF with minimum available memory of {avail * sizeof_dtype(A.dtype) / 2**20:.2f}MB"
        )
    if min_blocks is None:
        min_blocks = opt.chol_par_blk_multiplier
    block_sizes = calc_block_sizes(max_block_size, len(gpu_info), n, min_blocks)
    return parallel_potrf(
        A,
        block_sizes,
        [g.Id for g in gpu_info],
        work_slots=work_slots,
        stream_mode=stream_mode,
        copy_backend=copy_backend,
    )
