"""Multi-GPU, out-of-core LAUUM: ``L^T L`` for the lower triangle ``L`` of a C- or F-contiguous matrix."""

import collections
import functools
import itertools
from typing import Sequence

import torch

from falkon.c_ext import lauum_cuda
from falkon.utils.tensor_helpers import extract_fortran, extract_same_stride, is_contig, is_f_contig

from .ooc_potrf import _CudaRuntime

__all__ = ("par_lauum_lower",)


# The tile products are written with PyTorch matrix products on views, which mean the same thing in both memory
# orders. Only the diagonal-tile kernel ``lauum_cuda`` is column-major, and these two classes call it for each order.


class FLAUUMOps:
    """A is column-major: a view ``t`` is the column-major matrix ``t`` with leading dimension ``t.stride(1)``."""

    col_major = True
    # Triangle of the diagonal tile ``lauum`` writes, in PyTorch indices.
    result_upper = False

    @staticmethod
    def lauum(diag_in: torch.Tensor, out: torch.Tensor) -> None:
        """lower triangle of out <- tril(diag_in)^T tril(diag_in)"""
        lauum_cuda(n=diag_in.shape[0], A=diag_in, lda=diag_in.stride(1), B=out, ldb=out.stride(1), lower=True)


class CLAUUMOps:
    """A is row-major: a view ``t`` is the column-major matrix ``t^T`` with leading dimension ``t.stride(0)``."""

    col_major = False
    # The column-major kernel sees tril(diag_in)^T, an upper triangular matrix: it writes the upper triangle.
    result_upper = True

    @staticmethod
    def lauum(diag_in: torch.Tensor, out: torch.Tensor) -> None:
        """upper triangle of out <- tril(diag_in)^T tril(diag_in). Column-major, diag_in is its transpose, whose
        upper triangle U is tril(diag_in)^T, and the upper kernel computes U U^T."""
        lauum_cuda(n=diag_in.shape[0], A=diag_in, lda=diag_in.stride(0), B=out, ldb=out.stride(1), lower=False)


# Width of the panels the tile products below are split into. Matrix products on panels of this width run at full
# speed, and the parts computed in excess of a triangular product (diagonal blocks of the panels) stay small.
PANEL = 1024


def _panels(n: int, panel: int):
    """Bounds (i0, i1) of ceil(n / panel) panels of almost equal width (at most ``panel``) covering 0:n.

    Even widths avoid a tail panel of a few rows: besides wasting a launch, a 1-row panel makes ``addmm`` treat its
    1-row ``self`` as a bias and take cuBLASLt's fused bias path, which fails on such shapes
    (CUBLAS_STATUS_EXECUTION_FAILED, then an illegal memory access or wrong results).
    """
    q = -(-n // panel)
    bounds = [n * i // q for i in range(q + 1)]
    return zip(bounds[:-1], bounds[1:])


def _syrk(X: torch.Tensor, out: torch.Tensor, upper: bool, panel: int) -> None:
    """One triangle of out <- X^T X, the other set to zero.

    Like cuBLAS SYRK, only the blocks of panels on the requested side of the diagonal are computed: with q panels,
    (q + 1) / (2q) of the full product. Each row panel of the output is a single matrix product into ``out``.
    """
    n = X.shape[1]
    for i0, i1 in _panels(n, panel):
        cols = slice(i0, n) if upper else slice(0, i1)
        torch.mm(X[:, i0:i1].mT, X[:, cols], out=out[i0:i1, cols])
    if upper:
        out.triu_()
    else:
        out.tril_()


def _trmm_gemm(col_r: torch.Tensor, col_b: torch.Tensor, size_r: int, tri: torch.Tensor, tmp: torch.Tensor) -> None:
    """col_b[:size_r] <- tril(col_r[:size_r])^T col_b[:size_r] + col_r[size_r:]^T col_b[size_r:], in place.

    By panels of rows of the output, from the top: the panel at rows I = i0:i1 is
    ``tril(col_r[I, I])^T col_b[I] + col_r[i1:, I]^T col_b[i1:]``, which reads the rows of col_b from I down, which
    no panel has overwritten yet. The rest of the triangle of col_r[:size_r] goes into the second product, a GEMM.
    ``tri`` (panel x panel) and ``tmp`` (panel x size_b) hold the triangle and the first product.
    """
    for i0, i1 in _panels(size_r, tri.shape[0]):
        tri_i = torch.tril(col_r[i0:i1, i0:i1], out=tri[: i1 - i0, : i1 - i0])
        tmp_i = torch.mm(tri_i.mT, col_b[i0:i1], out=tmp[: i1 - i0])
        if col_r.shape[0] > i1 and i1 - i0 == 1:  # only for tiles of 1 row: no addmm, see _panels
            torch.mm(col_r[i1:, i0:i1].mT, col_b[i1:], out=col_b[i0:i1]).add_(tmp_i)
        elif col_r.shape[0] > i1:
            torch.addmm(tmp_i, col_r[i1:, i0:i1].mT, col_b[i1:], out=col_b[i0:i1])
        else:
            col_b[i0:i1].copy_(tmp_i)


class ColBufs:
    """GPU buffers for columns of tiles, used in turn, each with the events after which it may be overwritten.

    With two buffers, the next load goes to the buffer the current computation is not using, and overlaps it.
    Each buffer is released before the next one is taken.
    """

    def __init__(self, bufs: Sequence[torch.Tensor]):
        self.bufs = list(bufs)
        self.free_after: list = [[] for _ in self.bufs]
        self.current = -1

    def take(self):
        """The next buffer, and the events to wait for before overwriting it."""
        self.current = (self.current + 1) % len(self.bufs)
        return self.bufs[self.current], self.free_after[self.current]

    def release(self, events: list) -> None:
        """The buffer last taken may be overwritten after ``events``."""
        self.free_after[self.current] = events


class LauumGPUState:
    """Per-GPU buffers, and the events after which they may be overwritten. Matrices have the memory order of
    ``like`` (A), except the two tiles the column-major kernels write."""

    def __init__(
        self, rt, dev: int, like: torch.Tensor, max_bs: int, in_core: bool, scratch: bool, double_buffer: bool
    ):
        self.dev = dev
        self.streams = rt.streams(dev)
        n, dtype = like.shape[0], like.dtype

        def alloc(rows, cols):
            return extract_same_stride(rt.alloc(dev, rows * cols, dtype), size=(rows, cols), other=like)

        # In core, column r is read from A, and loads of column b are fast device copies: one buffer is enough.
        count = 2 if double_buffer and not in_core else 1
        self.col_b = ColBufs([alloc(n, max_bs) for _ in range(count)])
        self.col_r = None if in_core else ColBufs([alloc(n, max_bs) for _ in range(count)])
        # Work tile of the compute stream ("bulk"): the SYRK output of a diagonal tile, or the panel buffers of
        # _trmm_gemm for an off-diagonal one. The stream orders its uses. Panels of half a tile (rounded up, so
        # that a tile of odd size is two panels) fit.
        self.panel = max(1, min(PANEL, -(-max_bs // 2)))
        work = rt.alloc(dev, max(max_bs**2, self.panel * (max_bs + self.panel)), dtype)
        self.syrk_out = extract_fortran(work, size=(max_bs, max_bs), offset=0)
        self.panel_tmp = extract_same_stride(work, size=(self.panel, max_bs), other=like)  # A's order: cheap copies
        self.panel_tri = work[self.panel * max_bs : self.panel * (max_bs + self.panel)].view(self.panel, self.panel)
        self.diag_out = extract_fortran(rt.alloc(dev, max_bs**2, dtype), size=(max_bs, max_bs), offset=0)
        self.diag_out_free_after = None
        # Tiles stored transposed into a host matrix are reordered here first (to A's memory order).
        self.scratch = alloc(max_bs, max_bs) if scratch else None

    def s(self, role: str):
        return self.streams[role]


@torch.no_grad()
def _lauum_schedule(
    A: torch.Tensor, block_sizes: Sequence[int], rt, write_opposite: bool, in_core: bool, double_buffer: bool = True
) -> None:
    """
    Algorithm
    ---------
    The output R = L^T L is computed one column of tiles at a time. At step b the owner of each block-row r >= b
    computes R[r, b] from columns b and r of L (see the module comments), on a copy of column b: the step overwrites
    column b of A (without ``write_opposite``), which other GPUs may still be reading. Block-rows are dealt to the
    GPUs round robin. Out of core, column r is loaded for each tile (r, b); in core it is read from A.

    Output
    ------
    Without ``write_opposite`` R overwrites the lower triangle of A; with it, R goes to the upper triangle (diagonal
    included) and the strict lower triangle of A is preserved. Diagonal tiles are written whole: their other
    triangle is written back unchanged.

    Concurrency
    -----------
    As in ``ooc_potrf._potrf_schedule``: a single thread enqueues all the work, and dependencies between streams and
    GPUs are CUDA events. Per GPU: loads on ``h2d_bulk``, the tile products on ``bulk``, the diagonal LAUUM on
    ``crit`` (it runs alongside the SYRK), stores on ``d2h_bulk``. With ``double_buffer``, columns b and r each have
    two GPU buffers used in turn, so that the loads of the next column r and of the next step's column b overlap the
    current computation (out of core). The one dependency between GPUs: a store into column j of A waits for every
    read of column j enqueued before it (``col_reads[j]``). Columns are read at the steps up to j and written at step
    j, so this orders every write after the reads of the old values; the strict upper triangle, where
    ``write_opposite`` puts the off-diagonal tiles, is never read.
    """
    num_blocks = len(block_sizes)
    num_gpus = min(rt.num_devices, num_blocks)
    starts = [0, *itertools.accumulate(block_sizes)]
    n, max_bs = starts[-1], max(block_sizes)
    ops = FLAUUMOps if is_f_contig(A) else CLAUUMOps
    my_rows = [range(d, num_blocks, num_gpus) for d in range(num_gpus)]  # block-rows of each GPU
    devs = [
        LauumGPUState(rt, d, A, max_bs, in_core, scratch=write_opposite and not in_core, double_buffer=double_buffer)
        for d in range(num_gpus)
    ]
    col_reads = collections.defaultdict(list)  # j -> events after which reads of column j of A are done

    def a_tile(i, j):
        return A[starts[i] : starts[i + 1], starts[j] : starts[j + 1]]

    def wait_all(dev, role, events):
        for ev in events:
            if ev is not None:
                rt.wait(dev.dev, dev.s(role), ev)

    def compute(dev, role, fn, *deps):
        wait_all(dev, role, deps)
        rt.launch(dev.dev, dev.s(role), fn)
        return rt.record(dev.s(role))

    def load(dev, dst, src, deps):
        """dst (a GPU buffer) <- src (in A): both have A's memory order"""
        wait_all(dev, "h2d_bulk", deps)
        rt.copy(dev.dev, dev.s("h2d_bulk"), dst, src)
        return rt.record(dev.s("h2d_bulk"))

    def store(dev, dst, src, deps, reorder: bool):
        """dst (in A) <- src (on the GPU), on the d2h stream: everything that reuses src's memory waits for it.

        ``reorder``: src does not have A's memory order (it is a transposed view), and a 2D copy cannot write it.
        """
        stream = dev.s("d2h_bulk")
        wait_all(dev, "d2h_bulk", deps)
        if reorder and in_core:  # a strided copy kernel writes A directly
            rt.launch(dev.dev, stream, functools.partial(dst.copy_, src))
        elif reorder:  # reorder on the GPU, then copy. The stream orders the uses of the scratch buffer.
            scratch = dev.scratch[: dst.shape[0], : dst.shape[1]]
            rt.launch(dev.dev, stream, functools.partial(scratch.copy_, src))
            rt.copy(dev.dev, stream, dst, scratch)
        else:
            rt.copy(dev.dev, stream, dst, src)
        return rt.record(stream)

    def diagonal(dev, b, col_b, col_b_ready):
        size_b = block_sizes[b]
        diag_in, diag_out = col_b[:size_b], dev.diag_out[:size_b, :size_b]
        # diag_out is stored into A[b, b] as is, or transposed, so that the triangle the kernels write lands on the
        # output triangle. Its other triangle is first set so that the store writes back A's values there.
        transposed = ops.result_upper != write_opposite

        def lauum():
            diag_out.copy_(diag_in.mT if transposed else diag_in)
            ops.lauum(diag_in, diag_out)

        ev = compute(dev, "crit", lauum, col_b_ready, dev.diag_out_free_after)
        if starts[b + 1] < n:
            syrk_out = dev.syrk_out[:size_b, :size_b]  # the same triangle as the LAUUM, the other one zero
            compute(dev, "bulk", lambda: _syrk(col_b[size_b:], syrk_out, ops.result_upper, dev.panel), col_b_ready)
            ev = compute(dev, "bulk", lambda: diag_out.add_(syrk_out), ev)
        # diag_out is column-major in both orders (the kernels write it so), hence its transpose is row-major.
        src_col_major = not transposed
        dev.diag_out_free_after = store(
            dev,
            a_tile(b, b),
            diag_out.mT if transposed else diag_out,
            [ev, *col_reads[b]],
            reorder=src_col_major != ops.col_major,
        )

    def off_diagonal(dev, b, r, col_b, col_b_ready):
        size_r, start_r = block_sizes[r], starts[r]
        a_col_r = A[start_r:, start_r : start_r + size_r]
        if in_core:
            col_r, col_r_ready = a_col_r, None
        else:
            buf, free_after = dev.col_r.take()
            col_r = buf[: n - start_r, :size_r]
            col_r_ready = load(dev, col_r, a_col_r, free_after)
            col_reads[r].append(col_r_ready)
        tmp = dev.panel_tmp[:, : col_b.shape[1]]
        ev = compute(
            dev, "bulk", lambda: _trmm_gemm(col_r, col_b, size_r, dev.panel_tri, tmp), col_b_ready, col_r_ready
        )
        if in_core:
            col_reads[r].append(ev)
        else:
            dev.col_r.release([ev])
        if write_opposite:  # strict upper triangle: nobody reads it
            store(dev, a_tile(b, r), col_b[:size_r].mT, [ev], reorder=True)
        else:
            store(dev, a_tile(r, b), col_b[:size_r], [ev, *col_reads[b]], reorder=False)

    for b in range(num_blocks):
        # 1. Each GPU loads column b from its first block-row >= b down. Every load is enqueued (and recorded in
        #    col_reads[b]) before any store into column b.
        steps = []
        for dev in devs:
            rows = [r for r in my_rows[dev.dev] if r >= b]
            if not rows:
                continue
            col_b_start = starts[rows[0]]
            buf, free_after = dev.col_b.take()
            col_b = buf[: n - col_b_start, : block_sizes[b]]
            col_b_ready = load(dev, col_b, A[col_b_start:, starts[b] : starts[b + 1]], free_after)
            col_reads[b].append(col_b_ready)
            steps.append((dev, rows, col_b, col_b_start, col_b_ready))
        # 2. Tiles (r, b) of the GPU's block-rows. The diagonal one first: its SYRK reads rows of column b that the
        #    other tiles overwrite.
        for dev, rows, col_b, col_b_start, col_b_ready in steps:
            for r in rows:
                if r == b:
                    diagonal(dev, b, col_b, col_b_ready)
                else:
                    # column b from block-row r down
                    off_diagonal(dev, b, r, col_b[starts[r] - col_b_start :], col_b_ready)
            # Column b's buffer is free once this step's computations and stores (which read it) are done.
            dev.col_b.release([rt.record(dev.s(role)) for role in ("bulk", "crit", "d2h_bulk")])


def par_lauum_lower(
    A: torch.Tensor,
    block_sizes: Sequence[int],
    devices: Sequence[int],
    write_opposite: bool,
    double_buffer: bool = True,
) -> torch.Tensor:
    """In-place ``L^T L`` for the lower triangle ``L`` of A, on one or more GPUs.

    Parameters
    ----------
    A
        Square C- or F-contiguous matrix, on the host (preferably pinned, so that copies overlap computation) or on a
        GPU (then ``devices`` must be that GPU only).
    block_sizes
        Sizes of the tiles along each dimension; they must sum to ``A.shape[0]``. Each GPU needs buffers of
        ``n * max(block_sizes)`` elements: 2 out of core (4 with ``double_buffer``), 1 in core; and two tiles of
        ``max(block_sizes) ** 2`` elements (for blocks of 1, the work tile has 2 elements), plus one more out of
        core with ``write_opposite``.
    devices
        CUDA device indices. Block-rows are dealt to them round robin.
    write_opposite
        Write the result to the upper triangle and keep the strict lower triangle, instead of overwriting the
        lower triangle.
    double_buffer
        Out of core, two buffers for each column of tiles, so that loads overlap computation. No effect in core.
    """
    n = A.shape[0]
    if A.dim() != 2 or A.shape[1] != n:
        raise ValueError(f"A must be a square matrix, found shape {tuple(A.shape)}.")
    if not (is_f_contig(A) or is_contig(A)):
        raise NotImplementedError("Parallel LAUUM is only implemented for contiguous matrices")
    if sum(block_sizes) != n or any(b <= 0 for b in block_sizes):
        raise ValueError(f"block_sizes must be positive and sum to {n}.")
    if A.is_cuda and list(devices) != [A.device.index]:
        raise ValueError(f"A is on {A.device}: the in-core LAUUM must run on that device only.")

    rt = _CudaRuntime(devices)
    try:
        _lauum_schedule(A, block_sizes, rt, write_opposite, in_core=A.is_cuda, double_buffer=double_buffer)
    finally:
        rt.finish()  # also on errors: queued work may still use the GPU buffers
    return A
