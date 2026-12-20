import numpy as np
import torch

from falkon.la_helpers import copy_triang
from falkon.tests.conftest import torch_to_numpy_type


def gen_random_multi(*sizes, dtype, F=False, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.random(size=tuple(sizes), dtype=dtype)
    if F:
        return np.asfortranarray(out)
    return out


def gen_random(a, b, dtype, F=False, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.random(size=(a, b), dtype=dtype)
    if F:
        return np.asfortranarray(out)
    return out


def gen_random_pd(t, dtype, F=False, seed=0):
    if isinstance(dtype, torch.dtype):
        dtype = torch_to_numpy_type(dtype)
    A = torch.from_numpy(gen_random(t, t, dtype, F, seed))
    copy_triang(A, upper=True)
    A *= 1
    A += 2
    A += torch.eye(t, dtype=A.dtype) * t * 4
    return A
