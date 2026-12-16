"""Wrap the the various linear-algebra helpers which use c extension"""

import torch

from falkon.la_helpers.cpu_potrf import cpu_potrf
from falkon.la_helpers.tri_ops import (
    panel_copy_triang,
    panel_mul_triang,
    panel_vec_mul_triang,
    triton_copy_triang,
    triton_mul_triang,
    triton_vec_mul_triang,
)

__all__ = (
    "zero_triang",
    "mul_triang",
    "copy_triang",
    "vec_mul_triang",
    "potrf",
    "trsm",
    "square_norm",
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
