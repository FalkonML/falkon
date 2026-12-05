
import numpy as np
import scipy.linalg.lapack as sll
import torch


def cpu_potrf(A: torch.Tensor, upper: bool, clean: bool, overwrite: bool) -> torch.Tensor:
    """Potrf on a CPU tensor. Only one triangle is touched.

    Parameters
    ----------
    A
        A square tensor. Must be contiguous in one dimension.
    upper
        Whether the upper or lower triangle should be used
    clean
        Whether the non-factorized part of the matrix should be filled with zeros
    overwrite
        Whether the operation should be done in-place.
    """
    if A.stride(0) == 1:  # F-contig: matches LAPACK
        Anp, up = A.numpy(), upper
    elif A.stride(1) == 1:  # C-contig: its transpose is F-contig, flip the triangle
        Anp, up = A.T.numpy(), not upper
    else:
        raise ValueError("A must be contiguous in one dimension")
    fn = sll.dpotrf if Anp.dtype == np.float64 else sll.spotrf
    out, info = fn(Anp, lower=not up, clean=clean, overwrite_a=overwrite)
    if info != 0:
        raise RuntimeError(f"potrf failed with info={info}")
    if not overwrite:
        out_pt = torch.from_numpy(out)
        if A.stride(1) == 1:
            out_pt = out_pt.T
        return out_pt
    # overwrite branch
    if not np.shares_memory(out, Anp):  # f2py silently copied: should never happen
        raise RuntimeError("scipy potrf did not operate in-place")
    return A
    
