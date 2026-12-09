import dataclasses

import numpy as np
import pytest
import scipy.linalg.lapack as scll
import torch

from falkon.mmv_ops.utils import get_cublas_extra_mem
from falkon.options import FalkonOptions
from falkon.tests.conftest import memory_checker
from falkon.tests.gen_random import gen_random_pd
from falkon.utils import decide_cuda
from falkon.utils.helpers import sizeof_dtype
from falkon.utils.tensor_helpers import move_tensor
from falkon.ooc_ops.parallel_potrf import gpu_cholesky


TOL = {torch.float32: 1e-5, torch.float64: 1e-12}


def make_problem(n, dtype=torch.float64, device="cpu", order="F", upper=False, seed=0):
    """Column-major matrix whose lower triangle is SPD and whose strict upper triangle is data to preserve."""
    A = gen_random_pd(n, dtype=dtype, F=order == "F", seed=seed)
    chol_ref = torch.linalg.cholesky(A, upper=upper)
    if upper:
        other_triang = torch.tril(A, -1)
    else:
        other_triang = torch.triu(A, 1)
    A = move_tensor(A, device)
    return A, chol_ref, other_triang


def assert_factorized(A, chol_ref, other_triang, is_upper: bool, other_zeroed: bool):
    if is_upper:
        torch.testing.assert_close(A.triu(), chol_ref, rtol=TOL[A.dtype], atol=TOL[A.dtype])
        if not other_zeroed:
            assert torch.equal(A.tril(-1), other_triang), "the strict lower triangle was modified"
        else:
            assert torch.equal(A.tril(-1), torch.zeros_like(A))
    else:
        torch.testing.assert_close(A.tril(), chol_ref, rtol=TOL[A.dtype], atol=TOL[A.dtype])
        if not other_zeroed:
            assert torch.equal(A.triu(1), other_triang), "the strict upper triangle was modified"
        else:
            assert torch.equal(A.triu(1), torch.zeros_like(A))

# @pytest.fixture(scope="class", params=[4, 1000])
# def pd_data(request):
#     size = request.param
#     return gen_random_pd(size, "float64", F=False, seed=12)


def choose_on_dtype(dtype):
    if dtype == np.float64:
        return scll.dpotrf, 1e-12
    else:
        return scll.spotrf, 1e-5


def run_potrf_test(problem, opt, input_device, upper, clean, overwrite):
    # Convert pd_data to the appropriate form
    A, chol_ref, other_triang = problem
    A = move_tensor(A, input_device)

    orig_stride = A.stride()
    orig_ptr = A.data_ptr()

    with memory_checker(opt, extra_mem=get_cublas_extra_mem(n_streams=2)) as new_opt:
        C_gpu = gpu_cholesky(A, upper=upper, clean=clean, overwrite=overwrite, opt=new_opt)

    assert orig_stride == C_gpu.stride(), "gpu_cholesky modified matrix stride."
    if overwrite:
        assert orig_ptr == C_gpu.data_ptr(), "Data-pointer changed although overwrite is True."

    assert_factorized(C_gpu.cpu(), chol_ref, other_triang, is_upper=upper, other_zeroed=clean)


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("overwrite", [True, False])
class TestInCorePyTest:
    basic_options = FalkonOptions(debug=True, chol_placement="ic")

    @pytest.mark.parametrize("clean", [True, False])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("input_device", ["cpu", "cuda:0"])
    def test_in_core(self, dtype, order, upper, clean, overwrite, input_device):
        run_potrf_test(
            make_problem(n=1000, dtype=dtype, order=order, upper=upper),
            upper=upper,
            clean=clean,
            overwrite=overwrite,
            input_device=input_device,
            opt=self.basic_options,
        )

    @pytest.mark.full
    @pytest.mark.parametrize("clean,order,input_device", [pytest.param(False, "F", "cpu")])
    def test_ic_mem(self, dtype, order, upper, clean, overwrite, input_device):
        n = 1000
        if input_device.startswith("cuda"):
            max_mem = 2000
        else:
            # 1600 is needed!
            max_mem = max(1600, n * n * sizeof_dtype(dtype) * 1.5)
        opt = dataclasses.replace(self.basic_options, max_gpu_mem=max_mem)

        run_potrf_test(
            make_problem(n=n, dtype=dtype, order=order, upper=upper),
            upper=upper,
            clean=clean,
            overwrite=overwrite,
            input_device=input_device,
            opt=opt,
        )

    @pytest.mark.full
    @pytest.mark.parametrize("clean,order,input_device", [pytest.param(False, "F", "cpu")])
    def test_ic_mem_fail(self, dtype, order, upper, clean, overwrite, input_device):
        n = 1000
        if input_device.startswith("cuda"):
            max_mem = 10
        else:
            max_mem = n
        opt = dataclasses.replace(self.basic_options, max_gpu_mem=max_mem)
        # Will raise due to insufficient memory
        with pytest.raises(RuntimeError, match="Cannot run in-core POTRF but `chol_force_in_core` was specified."):
            run_potrf_test(
                make_problem(n=n, dtype=dtype, order=order, upper=upper),
                upper=upper,
                clean=clean,
                overwrite=overwrite,
                input_device=input_device,
                opt=opt,
            )


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
@pytest.mark.parametrize("overwrite", [True, False])
class TestOutOfCorePyTest:
    basic_options = FalkonOptions(debug=True, chol_placement="ooc")

    def test_start_cuda_fail(self, dtype, overwrite):
        with pytest.warns(UserWarning, match="Cannot run out of core Cholesky on matrix on device 'cuda:"):
            run_potrf_test(
                make_problem(n=1000, dtype=dtype, order="F", upper=False),
                upper=False,
                clean=False,
                overwrite=overwrite,
                input_device="cuda:0",
                opt=self.basic_options,
            )

    @pytest.mark.parametrize("clean", [True, False])
    @pytest.mark.parametrize(
        "order,upper",
        [
            pytest.param(
                "F",
                True,
                marks=[
                    pytest.mark.xfail(strict=True),
                ],
            ),  # Upper-F not possible
            pytest.param("C", True),
            pytest.param("F", False),
            pytest.param(
                "C",
                False,
                marks=[
                    pytest.mark.xfail(strict=True),
                ],
            ),  # Lower-C not possible
        ],
    )
    def test_ooc(self, dtype, order, upper, clean, overwrite):
        run_potrf_test(
            make_problem(n=1000, dtype=dtype, order=order, upper=upper),
            upper=upper,
            clean=clean,
            overwrite=overwrite,
            input_device="cpu",
            opt=self.basic_options,
        )

    @pytest.mark.parametrize(
        "clean,order,upper",
        [
            pytest.param(False, "C", True),
            pytest.param(True, "F", False),
        ],
    )
    def test_ooc_mem(self, dtype, order, upper, clean, overwrite):
        # 1600 is the minimum memory the fn seems to use (even for the 4x4 data)
        n = 1000
        max_mem = max(n * n * sizeof_dtype(dtype), 1600)
        opt = dataclasses.replace(self.basic_options, max_gpu_mem=max_mem)
        run_potrf_test(
            make_problem(n=n, dtype=dtype, order=order, upper=upper),
            upper=upper,
            clean=clean,
            overwrite=overwrite,
            input_device="cpu",
            opt=opt,
        )
