"""
Taken from nerfacc (https://github.com/KAIR-BAIR/nerfacc) (MIT Licence)

Copyright (c) 2022 Ruilong Li, UC Berkeley.
Copyright (c) 2023 Giacomo Meanti
"""

from collections.abc import Callable

import torch


def _make_lazy_cuda_func(name: str) -> Callable:
    def call_cuda(*args, **kwargs):
        from ._backend import _assert_has_ext

        _assert_has_ext()
        return getattr(torch.ops.falkon, name)(*args, **kwargs)

    return call_cuda

# Wrappers
cusolver_potrf_buffer_size = _make_lazy_cuda_func("cusolver_potrf_buffer_size")
cusolver_potrf = _make_lazy_cuda_func("cusolver_potrf")
cuda_version = _make_lazy_cuda_func("_cuda_version")
