"""Pairwise L1 (Manhattan) distances."""

import numpy as np
import torch

# ---------------------------------------------------------------------------------------------------------------
# CPU implementation (numba)
# ---------------------------------------------------------------------------------------------------------------

NUMBA_TILE_ROWS = 16
NUMBA_TILE_COLS = 64
NUMBA_ROW_BLOCK = 128
NUMBA_PACK_ELEMS = 8192
NUMBA_MAX_SUB = 16
_numba = None


def _get_numba():
    """Compile lazily, so the module imports where numba isn't installed."""
    global _numba
    if _numba is not None:
        return _numba
    import os

    import numba

    if "NUMBA_THREADING_LAYER" not in os.environ:
        # numba's default layer may pick an OpenMP runtime which crashes next to PyTorch's.
        numba.config.THREADING_LAYER = "workqueue"
    TI, TJ, RB = NUMBA_TILE_ROWS, NUMBA_TILE_COLS, NUMBA_ROW_BLOCK

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def manhattan_kernel(aT, bT, out, n_sub):
        # aT: [b, m, r1], bT: [b, m, r2], out: [b, r1, r2], all with any strides.
        nb, m, r1 = aT.shape
        r2 = bT.shape[2]
        CB = n_sub * TJ
        n_jb = (r2 + CB - 1) // CB
        n_ib = (r1 + RB - 1) // RB
        for t in numba.prange(nb * n_ib * n_jb):
            batch_idx = t // (n_ib * n_jb)
            ib = (t // n_jb) % n_ib
            jb0 = (t % n_jb) * CB
            a2 = aT[batch_idx]
            b2 = bT[batch_idx]
            # Pack this task's column band of x2 as [sub-tile, feature, column], contiguous.
            ns = min(n_sub, (r2 - jb0 + TJ - 1) // TJ)
            bpack = np.empty((ns, m, TJ), dtype=bT.dtype)
            for s in range(ns):
                j0 = jb0 + s * TJ
                nj = min(TJ, r2 - j0)
                for k in range(m):
                    for jj in range(nj):
                        bpack[s, k, jj] = b2[k, j0 + jj]
            acc = np.empty((TI, TJ), dtype=out.dtype)
            for i0 in range(ib * RB, min(r1, (ib + 1) * RB), TI):
                ni = min(TI, r1 - i0)
                for s in range(ns):
                    j0 = jb0 + s * TJ
                    nj = min(TJ, r2 - j0)
                    bs = bpack[s]
                    acc[:] = 0
                    for k in range(m):
                        # A contiguous 1D row with a runtime trip count: this form gets vectorized by LLVM.
                        # x1 is only read as scalars, so its strides don't matter.
                        brow = bs[k][:nj]
                        for ii in range(ni):
                            av = a2[k, i0 + ii]
                            crow = acc[ii]
                            for jj in range(nj):
                                crow[jj] += abs(av - brow[jj])
                    for ii in range(ni):
                        for jj in range(nj):
                            out[batch_idx, i0 + ii, j0 + jj] = acc[ii, jj]

    _numba = (numba, manhattan_kernel)
    return _numba


def cpu_manhattan_dist(x1: torch.Tensor, x2: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """CPU distances computed by a numba kernel on `torch.get_num_threads()` threads, in the dtype of ``out``."""
    numba, kernel = _get_numba()
    numba.set_num_threads(max(1, min(torch.get_num_threads(), numba.config.NUMBA_NUM_THREADS)))
    m = x1.shape[-1]
    n_sub = max(1, min(NUMBA_MAX_SUB, NUMBA_PACK_ELEMS // max(1, m * NUMBA_TILE_COLS)))
    kernel(
        x1.detach().transpose(-1, -2).numpy(),  # views: no copy, whatever the strides
        x2.detach().transpose(-1, -2).numpy(),
        out.detach().numpy(),
        n_sub,
    )
    return out


# ---------------------------------------------------------------------------------------------------------------
# CUDA implementation (triton)
# ---------------------------------------------------------------------------------------------------------------

TRITON_BLOCK_M = 64
TRITON_BLOCK_N = 64
TRITON_K_UNROLL = 4
TRITON_NUM_WARPS = 4
_triton = None


def _get_triton():
    """Compile lazily, so the module imports where triton isn't installed."""
    global _triton
    if _triton is not None:
        return _triton
    import triton
    import triton.language as tl

    globals()["tl"] = tl

    @triton.jit
    def manhattan_kernel(
        x1_ptr,
        x2_ptr,
        out_ptr,
        r1,
        r2,
        m,
        s1_b,
        s1_r,
        s1_k,
        s2_b,
        s2_r,
        s2_k,
        so_b,
        so_r,
        so_c,
        FP64: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_UNROLL: tl.constexpr,
    ):
        """One program per [BLOCK_M, BLOCK_N] tile of the output.

        The reduction over features is a sum of outer "differences": at every feature `k` a column of
        x1 and one of x2 are loaded, and their absolute broadcast difference is added to the tile.
        Out-of-range features load 0 from both inputs, so they add nothing.
        """
        pid = tl.program_id(0)
        batch = tl.program_id(1).to(tl.int64)
        num_n = tl.cdiv(r2, BLOCK_N)
        pid_m = pid // num_n
        pid_n = pid % num_n

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_r = rows < r1
        mask_c = cols < r2
        a_ptrs = x1_ptr + batch * s1_b + rows.to(tl.int64) * s1_r
        b_ptrs = x2_ptr + batch * s2_b + cols.to(tl.int64) * s2_r

        if FP64:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, m, K_UNROLL):
            for kk in tl.static_range(K_UNROLL):
                k_ok = (k0 + kk) < m
                a = tl.load(a_ptrs, mask=mask_r & k_ok, other=0.0).to(acc.dtype)
                b = tl.load(b_ptrs, mask=mask_c & k_ok, other=0.0).to(acc.dtype)
                acc += tl.abs(a[:, None] - b[None, :])
                # Advance the pointers instead of computing `k * stride`, which may overflow int32
                a_ptrs += s1_k
                b_ptrs += s2_k

        out_ptrs = out_ptr + batch * so_b + rows.to(tl.int64)[:, None] * so_r + cols.to(tl.int64)[None, :] * so_c
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_r[:, None] & mask_c[None, :])

    _triton = (triton, manhattan_kernel)
    return _triton


def triton_manhattan_dist(x1: torch.Tensor, x2: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """CUDA distances, written directly into ``out``: nothing is allocated."""
    if not out.is_cuda:
        raise NotImplementedError("triton is CUDA only")
    triton, kernel = _get_triton()
    b, r1, r2 = out.shape
    m = x1.shape[-1]
    grid = (triton.cdiv(r1, TRITON_BLOCK_M) * triton.cdiv(r2, TRITON_BLOCK_N), b)
    with torch.cuda.device(out.device):
        kernel[grid](
            x1,
            x2,
            out,
            r1,
            r2,
            m,
            *x1.stride(),
            *x2.stride(),
            *out.stride(),
            FP64=out.dtype == torch.float64,
            BLOCK_M=TRITON_BLOCK_M,
            BLOCK_N=TRITON_BLOCK_N,
            K_UNROLL=TRITON_K_UNROLL,
            num_warps=TRITON_NUM_WARPS,
        )
    return out
