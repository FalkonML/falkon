"""In-place operations on triangular matrices"""

from typing import overload

import torch

# ---------------------------------------------------------------------------------------------------------------
# Panel implementations (pure torch)
# ---------------------------------------------------------------------------------------------------------------

PANEL_SIZE = 256


@overload
def _f_order(A: torch.Tensor, upper: bool, side: int) -> tuple[torch.Tensor, bool, int]:
    ...

@overload
def _f_order(A: torch.Tensor, upper: bool, side: None = None) -> tuple[torch.Tensor, bool, None]:
    ...

def _f_order(A: torch.Tensor, upper: bool, side: int | None = None) -> tuple[torch.Tensor, bool, int | None]:
    """An F-ordered view of ``A``, with ``upper`` and ``side`` adjusted to it."""
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square matrix, found shape {tuple(A.shape)}")
    if A.stride(0) == 1:
        return A, upper, side
    if A.stride(1) == 1:  # C-ordered: work on the transpose
        return A.T, not upper, None if side is None else 1 - side
    raise ValueError(f"A must be contiguous in one dimension, found strides {A.stride()}")


def _scratch(F: torch.Tensor, block: int) -> torch.Tensor:
    b = min(block, F.shape[0])
    return torch.empty(b, b, dtype=F.dtype, device=F.device).T  # F-ordered, like the diagonal blocks


def panel_copy_triang(A: torch.Tensor, upper: bool) -> torch.Tensor:
    F, upper, _ = _f_order(A, upper)
    n = F.shape[0]
    S = _scratch(F, PANEL_SIZE)
    for j0 in range(0, n, PANEL_SIZE):
        j1 = min(j0 + PANEL_SIZE, n)
        D, s = F[j0:j1, j0:j1], S[: j1 - j0, : j1 - j0]
        if upper:  # upper -> lower
            F[j1:, j0:j1].copy_(F[j0:j1, j1:].T)
            s.copy_(D.T).tril_(-1)
            D.triu_().add_(s)
        else:  # lower -> upper
            F[j0:j1, j1:].copy_(F[j1:, j0:j1].T)
            s.copy_(D.T).triu_(1)
            D.tril_().add_(s)
    return A


def panel_mul_triang(A: torch.Tensor, upper: bool, preserve_diag: bool, multiplier: float) -> torch.Tensor:
    F, upper, _ = _f_order(A, upper)
    n = F.shape[0]
    S = _scratch(F, PANEL_SIZE)
    d = 1 if preserve_diag else 0  # offset of the scaled triangle from the diagonal
    for j0 in range(0, n, PANEL_SIZE):
        j1 = min(j0 + PANEL_SIZE, n)
        D, s = F[j0:j1, j0:j1], S[: j1 - j0, : j1 - j0]
        if upper:
            F[:j0, j0:j1].mul_(multiplier)
            s.copy_(D).tril_(d - 1)  # the part of D outside the triangle
            D.triu_(d).mul_(multiplier).add_(s)
        else:
            F[j1:, j0:j1].mul_(multiplier)
            s.copy_(D).triu_(1 - d)
            D.tril_(-d).mul_(multiplier).add_(s)
    return A


def panel_vec_mul_triang(A: torch.Tensor, vec: torch.Tensor, upper: bool, side: int) -> torch.Tensor:
    F, upper, side = _f_order(A, upper, side)  # pyright: ignore[reportAssignmentType]
    vec = vec.reshape(-1)
    n = F.shape[0]
    S = _scratch(F, PANEL_SIZE)
    for j0 in range(0, n, PANEL_SIZE):
        j1 = min(j0 + PANEL_SIZE, n)
        vc = vec[j0:j1]
        D, s = F[j0:j1, j0:j1], S[: j1 - j0, : j1 - j0]
        if upper:
            R, vr = F[:j0, j0:j1], vec[:j0]
            s.copy_(D).tril_(-1)
            D.triu_()
        else:
            R, vr = F[j1:, j0:j1], vec[j1:]
            s.copy_(D).triu_(1)
            D.tril_()
        if side == 0:  # row scaling
            R.mul_(vr[:, None])
            D.mul_(vc[:, None])
        else:  # column scaling
            R.mul_(vc)
            D.mul_(vc)
        D.add_(s)
    return A


# ---------------------------------------------------------------------------------------------------------------
# Triton implementations (CUDA only)
# ---------------------------------------------------------------------------------------------------------------

TRITON_BLOCK_SIZE = 64
_triton = None


def _get_triton():
    """Compile lazily, so the script runs where triton isn't installed (e.g. macOS)."""
    global _triton
    if _triton is not None:
        return _triton
    import triton
    import triton.language as tl

    globals()["tl"] = tl

    @triton.jit
    def tri_scale_kernel(
        a_ptr,
        v_ptr,
        mult_ptr,
        n,
        s_r,
        s_c,
        UPPER: tl.constexpr,
        DIAG_OFF: tl.constexpr,  # 0: the diagonal is scaled, 1: it isn't
        MODE: tl.constexpr,  # 0: scalar, 1: A[i, j] *= v[i], 2: A[i, j] *= v[j]
        BLOCK: tl.constexpr,
    ):
        bi = tl.program_id(0)
        bj = tl.program_id(1)
        if UPPER:
            if bj < bi:
                return
        else:
            if bj > bi:
                return
        rows = bi * BLOCK + tl.arange(0, BLOCK)
        cols = bj * BLOCK + tl.arange(0, BLOCK)
        r = rows[:, None]
        c = cols[None, :]
        if UPPER:
            mask = (c - r) >= DIAG_OFF
        else:
            mask = (r - c) >= DIAG_OFF
        mask = mask & (r < n) & (c < n)
        ptrs = a_ptr + r.to(tl.int64) * s_r + c.to(tl.int64) * s_c
        x = tl.load(ptrs, mask=mask)
        if MODE == 0:
            x = x * tl.load(mult_ptr)
        elif MODE == 1:
            x = x * tl.load(v_ptr + rows, mask=rows < n, other=0.0)[:, None]
        else:
            x = x * tl.load(v_ptr + cols, mask=cols < n, other=0.0)[None, :]
        tl.store(ptrs, x, mask=mask)

    @triton.jit
    def tri_copy_kernel(a_ptr, n, s_r, s_c, UPPER: tl.constexpr, BLOCK: tl.constexpr):
        """Tile (bi, bj) of the source triangle is transposed into tile (bj, bi)."""
        bi = tl.program_id(0)
        bj = tl.program_id(1)
        if UPPER:
            if bj < bi:
                return
        else:
            if bj > bi:
                return
        rows = bi * BLOCK + tl.arange(0, BLOCK)
        cols = bj * BLOCK + tl.arange(0, BLOCK)
        r = rows[:, None]
        c = cols[None, :]
        if UPPER:
            mask = c > r
        else:
            mask = r > c
        mask = mask & (r < n) & (c < n)
        x = tl.load(a_ptr + r.to(tl.int64) * s_r + c.to(tl.int64) * s_c, mask=mask)
        # Destination element (rr, cc) of the transposed tile holds source element (cc, rr)
        rr = cols[:, None]
        cc = rows[None, :]
        if UPPER:
            mask_t = rr > cc
        else:
            mask_t = cc > rr
        mask_t = mask_t & (rr < n) & (cc < n)
        tl.store(a_ptr + rr.to(tl.int64) * s_r + cc.to(tl.int64) * s_c, tl.trans(x), mask=mask_t)

    _triton = (triton, tri_scale_kernel, tri_copy_kernel)
    return _triton


def _check_triton_input(A: torch.Tensor):
    if not A.is_cuda:
        raise NotImplementedError("triton is CUDA only")
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square matrix, found shape {tuple(A.shape)}")


def triton_copy_triang(A: torch.Tensor, upper: bool) -> torch.Tensor:
    _check_triton_input(A)
    triton, _, copy_kernel = _get_triton()
    n = A.shape[0]
    grid = (triton.cdiv(n, TRITON_BLOCK_SIZE), triton.cdiv(n, TRITON_BLOCK_SIZE))
    with torch.cuda.device(A.device):
        copy_kernel[grid](A, n, A.stride(0), A.stride(1), UPPER=upper, BLOCK=TRITON_BLOCK_SIZE)
    return A


def triton_mul_triang(A: torch.Tensor, upper: bool, preserve_diag: bool, multiplier: float) -> torch.Tensor:
    _check_triton_input(A)
    triton, scale_kernel, _ = _get_triton()
    n = A.shape[0]
    # As a tensor: a python float would be passed to the kernel as float32, losing precision for float64 matrices.
    mult = torch.full((1,), multiplier, dtype=A.dtype, device=A.device)
    grid = (triton.cdiv(n, TRITON_BLOCK_SIZE), triton.cdiv(n, TRITON_BLOCK_SIZE))
    with torch.cuda.device(A.device):
        scale_kernel[grid](
            A,
            A,
            mult,
            n,
            A.stride(0),
            A.stride(1),
            UPPER=upper,
            DIAG_OFF=int(preserve_diag),
            MODE=0,
            BLOCK=TRITON_BLOCK_SIZE,
        )
    return A


def triton_vec_mul_triang(A: torch.Tensor, vec: torch.Tensor, upper: bool, side: int) -> torch.Tensor:
    _check_triton_input(A)
    triton, scale_kernel, _ = _get_triton()
    n = A.shape[0]
    vec = vec.reshape(-1).contiguous()
    grid = (triton.cdiv(n, TRITON_BLOCK_SIZE), triton.cdiv(n, TRITON_BLOCK_SIZE))
    with torch.cuda.device(A.device):
        scale_kernel[grid](
            A,
            vec,
            vec,
            n,
            A.stride(0),
            A.stride(1),
            UPPER=upper,
            DIAG_OFF=0,
            MODE=1 if side == 0 else 2,
            BLOCK=TRITON_BLOCK_SIZE,
        )
    return A
