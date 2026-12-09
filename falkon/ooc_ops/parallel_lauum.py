"""Multi-GPU, out-of-core LAUUM: ``L^T L`` for the lower triangle ``L`` of a C- or F-contiguous matrix."""

import collections
import functools
import itertools
from typing import List, Sequence

import torch

from falkon.c_ext import cublas_gemm, cublas_syrk, cublas_trmm, lauum_cuda
from falkon.utils.tensor_helpers import is_contig, is_f_contig

from .ooc_potrf import _CudaRuntime

__all__ = ("par_lauum_lower",)


# ---------------------------------------------------------------------------------------------------------------
# Memory orders
#
# The schedule works with PyTorch views and indices, which mean the same thing in both orders: the GPU buffers have the
# memory order of A, so that loads and stores are 2D copies (``_CudaRuntime.copy``). The tile operations call column-major kernels (cuBLAS and
# ``lauum_cuda``), and these two classes translate them for each order. Rows of a view are A's rows in both.
# In terms of views, the computations are:
#   diagonal tile:   R[b, b] = tril(D)^T tril(D) + X^T X,  D = col_b[:lb], X = col_b[lb:]   (LAUUM + SYRK)
#   tile (r, b):     R[r, b] = tril(Cr)^T Bb + Cr'^T Bb',  Cr = col_r[:m], Cr' = col_r[m:]  (TRMM + GEMM)
#                    with Bb = col_b rows of block r, Bb' = col_b rows below block r
# ---------------------------------------------------------------------------------------------------------------


class FLAUUMOps:
    """A is column-major: a view ``t`` is the column-major matrix ``t`` with leading dimension ``t.stride(1)``."""

    col_major = True
    # Triangle of the diagonal tile the LAUUM and SYRK below write, in PyTorch indices.
    result_upper = False

    @staticmethod
    def buf(flat: torch.Tensor, rows: int, cols: int, n: int, mbs: int) -> torch.Tensor:
        """column-major (rows x cols) view of a buffer of n * mbs elements, leading dimension n"""
        return flat[: n * cols].view(cols, n).mT[:rows]

    @staticmethod
    def tile(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """contiguous column-major (rows x cols) view of a buffer"""
        return _fortran_tile(flat, rows, cols)

    @staticmethod
    def syrk(X: torch.Tensor, out: torch.Tensor) -> None:
        """lower triangle of out <- X^T X"""
        cublas_syrk(
            A=X, lda=X.stride(1), alpha=1.0, C=out, ldc=out.stride(1), beta=0.0,
            upper=False, transpose=True, n=X.shape[1], k=X.shape[0],
        )

    @staticmethod
    def lauum(D: torch.Tensor, out: torch.Tensor) -> None:
        """lower triangle of out <- tril(D)^T tril(D)"""
        lauum_cuda(n=D.shape[0], A=D, lda=D.stride(1), B=out, ldb=out.stride(1), lower=True)

    @staticmethod
    def trmm_gemm(cr: torch.Tensor, ccb: torch.Tensor, m: int) -> None:
        """ccb[:m] <- tril(cr[:m])^T ccb[:m] + cr[m:]^T ccb[m:]"""
        lb = ccb.shape[1]
        cublas_trmm(
            A=cr, lda=cr.stride(1), alpha=1.0, B=ccb, ldb=ccb.stride(1), C=ccb, ldc=ccb.stride(1),
            left=True, upper=False, transpose=True, unitriangular=False, m=m, n=lb,
        )
        if cr.shape[0] > m:
            cublas_gemm(
                A=cr[m:], lda=cr.stride(1), alpha=1.0, B=ccb[m:], ldb=ccb.stride(1), C=ccb, ldc=ccb.stride(1),
                beta=1.0, transa=True, transb=False, m=m, n=lb, k=cr.shape[0] - m,
            )


class CLAUUMOps:
    """A is row-major: a view ``t`` is the column-major matrix ``t^T`` with leading dimension ``t.stride(0)``.

    So each operation below is the transpose of the one of ``FLAUUMOps``.
    """

    col_major = False
    # The column-major kernels see tril(D)^T, an upper triangular matrix: they write the upper triangle.
    result_upper = True

    @staticmethod
    def buf(flat: torch.Tensor, rows: int, cols: int, n: int, mbs: int) -> torch.Tensor:
        """row-major (rows x cols) view of a buffer of n * mbs elements, leading dimension mbs"""
        return flat[: rows * mbs].view(rows, mbs)[:, :cols]

    @staticmethod
    def tile(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """contiguous row-major (rows x cols) view of a buffer"""
        return flat[: rows * cols].view(rows, cols)

    @staticmethod
    def syrk(X: torch.Tensor, out: torch.Tensor) -> None:
        """upper triangle of out <- X^T X. Column-major, X is X^T (n x k) and this is X^T (X^T)^T."""
        cublas_syrk(
            A=X, lda=X.stride(0), alpha=1.0, C=out, ldc=out.stride(1), beta=0.0,
            upper=True, transpose=False, n=X.shape[1], k=X.shape[0],
        )

    @staticmethod
    def lauum(D: torch.Tensor, out: torch.Tensor) -> None:
        """upper triangle of out <- tril(D)^T tril(D). Column-major, D is D^T, whose upper triangle U is tril(D)^T,
        and the upper kernel computes U U^T."""
        lauum_cuda(n=D.shape[0], A=D, lda=D.stride(0), B=out, ldb=out.stride(1), lower=False)

    @staticmethod
    def trmm_gemm(cr: torch.Tensor, ccb: torch.Tensor, m: int) -> None:
        """ccb[:m] <- tril(cr[:m])^T ccb[:m] + cr[m:]^T ccb[m:].

        Column-major the output is ccb[:m]^T (lb x m) <- ccb[:m]^T tril(cr[:m]) + ccb[m:]^T cr[m:], where cr[:m] is
        seen as its transpose, upper triangular.
        """
        lb = ccb.shape[1]
        cublas_trmm(
            A=cr, lda=cr.stride(0), alpha=1.0, B=ccb, ldb=ccb.stride(0), C=ccb, ldc=ccb.stride(0),
            left=False, upper=True, transpose=True, unitriangular=False, m=lb, n=m,
        )
        if cr.shape[0] > m:
            cublas_gemm(
                A=ccb[m:], lda=ccb.stride(0), alpha=1.0, B=cr[m:], ldb=cr.stride(0), C=ccb, ldc=ccb.stride(0),
                beta=1.0, transa=False, transb=True, m=lb, n=m, k=cr.shape[0] - m,
            )


def _fortran_tile(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return flat[: rows * cols].view(cols, rows).mT


# ---------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------


class _ColumnBuffers:
    """Buffers of ``n * mbs`` elements used in turn, each with the events after which it may be overwritten.

    With two buffers, the next load goes to the buffer the current computation is not using, and overlaps it.
    """

    def __init__(self, rt, dev: int, count: int, numel: int, dtype: torch.dtype):
        self.bufs = [rt.alloc(dev, numel, dtype) for _ in range(count)]
        self.free: List[list] = [[] for _ in range(count)]
        self.next = 0

    def take(self):
        """The next buffer, and the events to wait for before overwriting it."""
        i = self.next
        self.next = (i + 1) % len(self.bufs)
        return i, self.bufs[i], self.free[i]

    def release(self, i: int, events: list) -> None:
        self.free[i] = events


class _LauumGPUState:
    """Per-GPU buffers, and the events after which each may be overwritten."""

    def __init__(
        self, rt, dev: int, n: int, mbs: int, dtype: torch.dtype, in_core: bool, scratch: bool, double_buffer: bool
    ):
        self.dev = dev
        self.streams = rt.streams(dev)
        # In core, column r is read from A, and loads of column b are fast device copies: one buffer is enough.
        count = 2 if double_buffer and not in_core else 1
        self.col_b = _ColumnBuffers(rt, dev, count, n * mbs, dtype)
        self.col_r = None if in_core else _ColumnBuffers(rt, dev, count, n * mbs, dtype)
        self.syrk = _fortran_tile(rt.alloc(dev, mbs * mbs, dtype), mbs, mbs)
        self.diag = _fortran_tile(rt.alloc(dev, mbs * mbs, dtype), mbs, mbs)
        # Tiles stored transposed into a host matrix are reordered here first (to A's memory order).
        self.scratch = rt.alloc(dev, mbs * mbs, dtype) if scratch else None
        self.diag_free = None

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
    computes R[r, b] from column b and column r of L (see the module comments), on a copy of column b: the step
    overwrites column b of A (without ``write_opposite``), which other GPUs may still be reading. Block-rows are
    dealt to the GPUs round robin. Out of core, column r is loaded for each tile (r, b); in core it is read from A.

    Output
    ------
    Without ``write_opposite`` R overwrites the lower triangle of A; with it, R goes to the upper triangle (diagonal
    included) and the strict lower triangle of A is preserved. Diagonal tiles are written whole: their other
    triangle is written back unchanged.

    Concurrency
    -----------
    As in ``ooc_potrf._potrf_schedule``: a single thread enqueues all the work, and dependencies between streams and
    GPUs are CUDA events. Per GPU: loads on ``h2d_bulk``, TRMM / GEMM / SYRK on ``bulk``, the diagonal LAUUM on
    ``crit`` (it runs alongside the SYRK), stores on ``d2h_bulk``. With ``double_buffer``, columns b and r each have
    two GPU buffers used in turn, so that the loads of the next column r and of the next step's column b overlap the
    current computation (out of core). The one dependency between GPUs: a store into
    column j of A waits for every read of column j enqueued before it (``reads[j]``). Columns are read at the
    steps up to j and written at step j, so this orders every write after the reads of the old values; the strict
    upper triangle, where ``write_opposite`` puts the off-diagonal tiles, is never read.
    """
    nb = len(block_sizes)
    G = min(rt.num_devices, nb)
    starts = [0, *itertools.accumulate(block_sizes)]
    n, mbs = starts[-1], max(block_sizes)
    order_ops = FLAUUMOps if is_f_contig(A) else CLAUUMOps
    owner = [b % G for b in range(nb)]
    rows = [[b for b in range(nb) if owner[b] == d] for d in range(G)]
    devs = [
        _LauumGPUState(
            rt, d, n, mbs, A.dtype, in_core, scratch=write_opposite and not in_core, double_buffer=double_buffer
        )
        for d in range(G)
    ]
    reads = collections.defaultdict(list)  # column j -> events after which reads of column j of A are done

    def blk(i, j):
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
        wait_all(dev, "d2h_bulk", deps)
        if reorder and in_core:  # one strided copy kernel
            rt.launch(dev.dev, dev.s("d2h_bulk"), lambda: dst.copy_(src))
        else:
            if reorder:  # reorder on the GPU, then copy. The stream orders the uses of the scratch buffer.
                scratch = order_ops.tile(dev.scratch, *dst.shape)
                # strided copy kernel
                rt.launch(dev.dev, dev.s("d2h_bulk"), functools.partial(scratch.copy_, src))
                rt.copy(dev.dev, dev.s("d2h_bulk"), dst, scratch)
            else:
                rt.copy(dev.dev, dev.s("d2h_bulk"), dst, src)
        return rt.record(dev.s("d2h_bulk"))

    def diagonal(dev, b, cb, cb_ready):
        lb = block_sizes[b]
        D, T = cb[:lb], dev.diag[:lb, :lb]
        # T is stored into A[b, b] as is, or transposed, so that the triangle the kernels write lands on the output
        # triangle. Its other triangle is first set so that the store writes back A's values there.
        transposed = order_ops.result_upper != write_opposite

        def lauum():
            T.copy_(D.mT if transposed else D)
            order_ops.lauum(D, T)

        ev = compute(dev, "crit", lauum, cb_ready, dev.diag_free)
        if starts[b + 1] < n:
            S = dev.syrk[:lb, :lb]  # its other triangle stays zero: zeroed at the start, never written
            compute(dev, "bulk", lambda: order_ops.syrk(cb[lb:], S), cb_ready)
            ev = compute(dev, "bulk", lambda: T.add_(S), ev)
        # T is column-major in both orders (the kernels write it so), hence T.mT is row-major.
        src_col_major = not transposed
        dev.diag_free = store(
            dev, blk(b, b), T.mT if transposed else T, [ev, *reads[b]], reorder=src_col_major != order_ops.col_major
        )

    def off_diagonal(dev, b, r, cb, cb_start, cb_ready):
        m, r0 = block_sizes[r], starts[r]
        col_r = A[r0:, r0 : r0 + m]
        if in_core:
            cr, cr_ready = col_r, None
        else:
            slot, flat, free = dev.col_r.take()
            cr = order_ops.buf(flat, n - r0, m, n, mbs)
            cr_ready = load(dev, cr, col_r, free)
            reads[r].append(cr_ready)
        ccb = cb[r0 - cb_start :]  # rows of column b from block-row r down
        ev = compute(dev, "bulk", lambda: order_ops.trmm_gemm(cr, ccb, m), cb_ready, cr_ready)
        if in_core:
            reads[r].append(ev)
        else:
            dev.col_r.release(slot, [ev])
        if write_opposite:  # strict upper triangle: nobody reads it
            store(dev, blk(b, r), ccb[:m].mT, [ev], reorder=True)
        else:
            store(dev, blk(r, b), ccb[:m], [ev, *reads[b]], reorder=False)

    for dev in devs:
        compute(dev, "bulk", dev.syrk.zero_)

    for b in range(nb):
        # 1. Each GPU loads column b from its first block-row >= b down. Every load is enqueued (and recorded in
        #    reads[b]) before any store into column b.
        steps = []
        for dev in devs:
            mine = [r for r in rows[dev.dev] if r >= b]
            if not mine:
                continue
            cb_start = starts[mine[0]]
            slot, flat, free = dev.col_b.take()
            cb = order_ops.buf(flat, n - cb_start, block_sizes[b], n, mbs)
            cb_ready = load(dev, cb, A[cb_start:, starts[b] : starts[b + 1]], free)
            reads[b].append(cb_ready)
            steps.append((dev, mine, slot, cb, cb_start, cb_ready))
        # 2. Tiles (r, b) of the GPU's block-rows. The diagonal one first: its SYRK reads rows of column b that the
        #    other tiles overwrite.
        for dev, mine, slot, cb, cb_start, cb_ready in steps:
            for r in mine:
                if r == b:
                    diagonal(dev, b, cb, cb_ready)
                else:
                    off_diagonal(dev, b, r, cb, cb_start, cb_ready)
            # Column b's buffer is free once this step's computations and stores (which read it) are done.
            dev.col_b.release(slot, [rt.record(dev.s(role)) for role in ("bulk", "crit", "d2h_bulk")])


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
        ``max(block_sizes) ** 2`` elements, plus one more out of core with ``write_opposite``.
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
