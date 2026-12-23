"""Wrap low level linear algebra functions"""

import torch

from falkon.la_helpers.cpu_potrf import cpu_potrf
from falkon.la_helpers.manhattan import cpu_manhattan_dist, triton_manhattan_dist
from falkon.la_helpers.tri_ops import (
    panel_copy_triang,
    panel_mul_triang,
    panel_vec_mul_triang,
    triton_copy_triang,
    triton_mul_triang,
    triton_vec_mul_triang,
)
from falkon.utils.tensor_helpers import create_same_stride

__all__ = (
    "zero_triang",
    "mul_triang",
    "copy_triang",
    "vec_mul_triang",
    "potrf",
    "trsm",
    "square_norm",
    "manhattan_dist",
)


def zero_triang(mat: torch.Tensor, upper: bool) -> torch.Tensor:
    """Set the upper/lower triangle of a square matrix to 0.

    Note that the diagonal will be preserved, and that this function
    operates in-place.

    Parameters
    ----------
    mat
        The input 2D tensor. This can also be a CUDA tensor.
    upper
        Whether to zero-out the upper, or the lower triangular part of `mat`.

    Returns
    -------
    mat
        The same tensor as was passed as a input with the upper or lower triangle zeroed-out.
    """
    return mat.tril_() if upper else mat.triu_()


def mul_triang(mat: torch.Tensor, upper: bool, preserve_diag: bool, multiplier: float) -> torch.Tensor:
    """Multiply a triangular matrix by a scalar.

    The input is a square matrix, and parameters determine what exactly is the triangular
    part which will be multiplied. CUDA and CPU tensors as well as numpy arrays
    are supported.
    This operation runs in-place.

    Parameters
    ----------
    mat
        The input square tensor. This can also be a CUDA tensor.
    upper
        Whether to consider the upper, or the lower triangular part of `mat`.
    preserve_diag
        Whether the diagonal of `mat` will be multiplied. If `preserve_diag=True`, then the
        diagonal will not be multiplied.
    multiplier
        The scalar by which the triangular input matrix will be multiplied.

    Returns
    -------
    mat
        The same tensor as was passed as input, with the desired operation performed on it.
    """
    if mat.is_cuda:
        return triton_mul_triang(mat, upper, preserve_diag, multiplier)
    else:
        return panel_mul_triang(mat, upper, preserve_diag, multiplier)


def copy_triang(mat: torch.Tensor, upper: bool) -> torch.Tensor:
    """Copy one triangle of `mat` to the other, making it symmetric.

    The input is a square matrix: CUDA and CPU tensors as well as numpy arrays are supported.
    This operation runs in-place.

    Parameters
    ----------
    mat
        The input square tensor, or numpy array. This can also be a CUDA tensor.
    upper
        If `upper=True` the upper triangle will be copied into the lower triangle of `mat`,
        otherwise the lower triangle of `mat` will be copied into its upper triangle.

    Returns
    -------
    mat
        The same tensor, with the desired operation performed on it.
        The output matrix will be symmetric.
    """
    if mat.is_cuda:
        return triton_copy_triang(mat, upper)
    else:
        return panel_copy_triang(mat, upper)


def vec_mul_triang(mat: torch.Tensor, multipliers: torch.Tensor, upper: bool, side: int) -> torch.Tensor:
    multipliers = multipliers.reshape(-1)
    if mat.is_cuda:
        return triton_vec_mul_triang(mat, multipliers, upper, side)
    else:
        return panel_vec_mul_triang(mat, multipliers, upper, side)


def potrf(mat: torch.Tensor, upper: bool, clean: bool, overwrite: bool, cuda: bool) -> torch.Tensor:
    if mat.is_cuda or cuda:
        raise NotImplementedError(
            "'potrf' is only implemented for CPU tensors. See the ooc_ops module for CUDA implementations."
        )
    return cpu_potrf(mat, upper, clean, overwrite)


def trsm(v: torch.Tensor, A: torch.Tensor, alpha: float, lower: int = 0, transpose: int = 0) -> torch.Tensor:
    if transpose:
        A = A.transpose(-2, -1)
    upper = lower == 0 if not transpose else lower != 0
    if alpha != 1.0:
        v = v * alpha
    return torch.linalg.solve_triangular(A, v, upper=upper, left=True)


def square_norm(mat: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Sum of squares of `mat` along dimension `dim`. Supports autograd.

    Note that this allocates a temporary tensor of the same size as `mat`: callers which
    plan their memory usage (e.g. through :meth:`falkon.kernels.Kernel.extra_mem`) must
    account for it.
    """
    return mat.square().sum(dim=dim, keepdim=keepdim)


def manhattan_dist(x1: torch.Tensor, x2: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Pairwise L1 distances between rows of `x1` and of `x2`.

    ``out[..., i, j] = sum_k |x1[..., i, k] - x2[..., j, k]|``, for 2D or 3D (batched) inputs.

    Parameters
    ----------
    x1
        Tensor of shape ``[r1, m]`` or ``[b, r1, m]``.
    x2
        Tensor of shape ``[r2, m]`` or ``[b, r2, m]``.
    out
        Optional output tensor of shape ``[r1, r2]`` or ``[b, r1, r2]``, of any strides. If None, it is
        allocated with the same memory layout as `x1`.

    Returns
    -------
    out
        The distances. This is the `out` tensor, if it was given.

    Note
    ----
    If `x1` or `x2` require gradients, the distances are computed with :func:`torch.cdist`, which is
    differentiable but allocates the whole output.
    """
    if x1.dim() < 2 or x1.dim() > 3:
        raise RuntimeError(f"manhattan_dist only supports at 2D and 3D tensors, x1 got {x1.dim()}D")
    if x2.dim() < 2 or x2.dim() > 3:
        raise RuntimeError(f"manhattan_dist only supports at 2D and 3D tensors, x2 got {x2.dim()}D")
    if x1.dim() != x2.dim():
        raise RuntimeError(f"x1 and x2 must have the same number of dimensions. x1: {x1.dim()}D x2: {x2.dim()}D")
    if x1.shape[-1] != x2.shape[-1]:
        raise RuntimeError(f"x1 and x2 must have the same number of columns. x1: {x1.shape[-1]} x2: {x2.shape[-1]}")
    if x1.dim() == 3 and x1.shape[0] != x2.shape[0]:
        raise RuntimeError(f"x1 and x2 must have the same batch dimension. x1: {x1.shape[0]} x2: {x2.shape[0]}")
    if x1.device != x2.device or x1.dtype != x2.dtype:
        raise RuntimeError(
            f"x1 and x2 must have the same device and dtype. x1: {x1.device}, {x1.dtype} x2: {x2.device}, {x2.dtype}"
        )
    expected_out_shape = list(x1.shape[:-1]) + [x2.shape[-2]]

    if torch.is_grad_enabled() and (x1.requires_grad or x2.requires_grad):
        dist = torch.cdist(x1, x2, p=1)
        return dist if out is None else out.copy_(dist)

    if out is None:
        out = create_same_stride(tuple(expected_out_shape), other=x1, dtype=x1.dtype, device=x1.device)
    if list(out.shape) != expected_out_shape:
        raise RuntimeError(f"Output shape should be {expected_out_shape}. Got {list(out.shape)}")
    if out.device != x1.device or out.dtype != x1.dtype:
        raise RuntimeError(
            f"out must have the same device and dtype as the inputs. out: {out.device}, {out.dtype} "
            f"inputs: {x1.device}, {x1.dtype}"
        )
    if out.numel() == 0:
        return out
    if x1.shape[-1] == 0:
        return out.zero_()

    if x1.dim() == 2:
        x1_, x2_, out_ = x1[None], x2[None], out[None]
    else:
        x1_, x2_, out_ = x1, x2, out
    if out.is_cuda:
        triton_manhattan_dist(x1_, x2_, out_)
    else:
        cpu_manhattan_dist(x1_, x2_, out_)
    return out
