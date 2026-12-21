import collections
import dataclasses
import functools
import random
from unittest import mock

import numpy as np
import pytest
import torch

from falkon.mmv_ops.utils import get_cublas_extra_mem
from falkon.ooc_ops import ooc_potrf as ooc_potrf_mod
from falkon.ooc_ops.ooc_potrf import (
    MeasuredHardware,
    _block_owners,
    _potrf_schedule,
    gpu_cholesky,
    ic_potrf,
    ooc_potrf,
    timed_block_sizes,
)
from falkon.ooc_ops.ooc_utils import STREAM_ROLES
from falkon.options import FalkonOptions
from falkon.tests.conftest import memory_checker
from falkon.tests.gen_random import gen_random_pd
from falkon.utils import decide_cuda, device_copy
from falkon.utils.helpers import sizeof_dtype
from falkon.utils.tensor_helpers import move_tensor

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


def run_potrf_test(problem, opt, input_device, upper, clean, overwrite, extra_mem=None):
    # Convert pd_data to the appropriate form
    A, chol_ref, other_triang = problem
    A = move_tensor(A, input_device)

    orig_stride = A.stride()
    orig_ptr = A.data_ptr()

    if extra_mem is None:
        extra_mem = get_cublas_extra_mem(n_streams=2)
    with memory_checker(opt, extra_mem=extra_mem) as new_opt:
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

    def test_not_positive_definite(self, dtype, upper, overwrite):
        A, _, _ = make_problem(n=600, dtype=dtype, order="F", upper=upper)
        A[437, 437] = -1e4
        with pytest.raises(RuntimeError, match="leading minor of order 438 is not positive definite"):
            ic_potrf(A, upper=upper, device=torch.cuda.current_device())


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
@pytest.mark.parametrize("overwrite", [True, False])
class TestOutOfCorePyTest:
    basic_options = FalkonOptions(debug=True, chol_placement="ooc")

    def test_cuda_input_fail(self, dtype, overwrite):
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
        n, budget = 2000, 8 * 2**20  # the matrix alone takes 32MB
        opt = dataclasses.replace(self.basic_options, max_gpu_mem=budget)
        A, chol_ref, other_tri = make_problem(n=n, dtype=dtype, order=order, upper=upper)
        A = A.pin_memory()
        # 1. Not enough extra mem causes failure (means we're at the limit)
        with pytest.raises(MemoryError):
            extra_too_low = get_cublas_extra_mem(None, 2) - 2 * 2**20
            run_potrf_test(
                (A, chol_ref, other_tri),
                upper=upper,
                clean=clean,
                overwrite=overwrite,
                input_device="cpu",
                opt=opt,
                extra_mem=extra_too_low,
            )
        # 2. Correct extra mem passes
        A, chol_ref, other_tri = make_problem(n=n, dtype=dtype, order=order, upper=upper)
        A = A.pin_memory()
        run_potrf_test(
            (A, chol_ref, other_tri),
            upper=upper,
            clean=clean,
            overwrite=overwrite,
            input_device="cpu",
            opt=opt,
        )

    @pytest.mark.parametrize(
        "num_gpus",
        [
            pytest.param(1, marks=pytest.mark.skipif(torch.cuda.device_count() < 1, reason="Needs 1 GPUs.")),
            pytest.param(2, marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs 2 GPUs.")),
        ],
    )
    def test_not_positive_definite(self, num_gpus, dtype, overwrite):
        A, _, _ = make_problem(n=600, dtype=dtype, order="F", upper=False)
        A[437, 437] = -1e4
        with pytest.raises(RuntimeError, match="leading minor of order 438 is not positive definite"):
            ooc_potrf(
                A,
                block_sizes=[150] * 4,
                devices=list(range(num_gpus)),
                work_slots=2,
            )


def test_block_owners():
    assert _block_owners(8, 3) == [0, 1, 2, 2, 1, 0, 0, 1]
    assert _block_owners(3, 1) == [0, 0, 0]
    assert _block_owners(2, 4) == [0, 1]


# PyTorch versions of the cuSOLVER / cuBLAS tile kernels of ``ooc_potrf``, to run the schedule on CPU.


def _torch_potrf_workspace_size(tile, sizes):
    return 0


def _torch_potrf_tile(t, workspace):
    L, info = torch.linalg.cholesky_ex(t)  # reads the lower triangle only
    t.triu_(1).add_(L)  # write the factor, keep the strict upper triangle
    return info


def _torch_syrk_tile(t, L):
    t.sub_(torch.mm(L, L.mT).tril_())  # leave the strict upper triangle alone


@pytest.fixture
def torch_tile_kernels():
    with (
        mock.patch.object(ooc_potrf_mod, "_potrf_workspace_size", _torch_potrf_workspace_size),
        mock.patch.object(ooc_potrf_mod, "_potrf_tile", _torch_potrf_tile),
        mock.patch.object(ooc_potrf_mod, "_syrk_tile", _torch_syrk_tile),
    ):
        yield


class _SimStream:
    def __init__(self):
        self.queue = collections.deque()


class _SimEvent:
    def __init__(self, stream):
        self.stream = stream
        self.done = False


class SimRuntime:
    """CPU stand-in for ``_CudaRuntime``.
    Work runs in ``finish``, in a random order allowed by the dependencies.
    """

    def __init__(self, num_devices: int, seed: int, max_burst: int = 6):
        self.num_devices = num_devices
        self._roles = [{r: _SimStream() for r in STREAM_ROLES} for _ in range(num_devices)]
        self.rng = random.Random(seed)
        self.max_burst = max_burst

    def streams(self, d):
        return self._roles[d]

    def alloc(self, d, numel, dtype):
        # reading unwritten memory poisons the result
        return torch.full((numel,), float("nan"), dtype=dtype)

    def launch(self, d, stream, fn):
        stream.queue.append(("run", fn))

    def record(self, stream):
        ev = _SimEvent(stream)
        stream.queue.append(("record", ev))
        return ev

    def wait(self, d, stream, ev):
        if ev.stream is not stream:
            stream.queue.append(("wait", ev))

    def _sim_memcpy_1d(self, src_tensor, dest_tensor, count):
        numel = count // src_tensor.element_size()
        dest_tensor.as_strided((numel,), (1,)).copy_(src_tensor.as_strided((numel,), (1,)))

    def _sim_memcpy_2d(self, src_tensor, src_pitch, dest_tensor, dest_pitch, width, height):
        """cudaMemcpy2DAsync on CPU tensors: ``height`` rows of ``width`` bytes, at the given pitches (in bytes)."""
        es = src_tensor.element_size()
        assert width % es == 0 and src_pitch % es == 0 and dest_pitch % es == 0
        assert src_pitch >= width and dest_pitch >= width, "cudaMemcpy2D rejects pitches smaller than the width"
        shape = (height, width // es)
        dest_tensor.as_strided(shape, (dest_pitch // es, 1)).copy_(src_tensor.as_strided(shape, (src_pitch // es, 1)))

    def _sim_copy(self, dst, src):
        """The copy ``_CudaRuntime.copy`` makes (the same dispatch to 1D / 2D copies), on CPU tensors."""
        with (
            mock.patch.object(device_copy, "cuda_1d_copy_async", self._sim_memcpy_1d),
            mock.patch.object(device_copy, "cuda_2d_copy_async", self._sim_memcpy_2d),
        ):
            device_copy.copy_to_device(*dst.shape, src, 0, 0, dst, 0, 0, non_blocking=True)

    def copy(self, d, stream, dst, src):
        stream.queue.append(("run", functools.partial(self._sim_copy, dst, src)))

    @staticmethod
    def _runnable(item):
        kind, payload = item
        return kind != "wait" or payload.done

    def finish(self):
        streams = list({id(s): s for roles in self._roles for s in roles.values()}.values())
        while True:
            runnable = [s for s in streams if s.queue and self._runnable(s.queue[0])]
            if not runnable:
                if any(s.queue for s in streams):
                    raise RuntimeError("Deadlock: every non-empty stream waits on an event that never completes.")
                return
            # Run a random stream for a random number of steps: lets some streams get far ahead of others.
            s = self.rng.choice(runnable)
            for _ in range(self.rng.randint(1, self.max_burst)):
                if not s.queue or not self._runnable(s.queue[0]):
                    break
                kind, payload = s.queue.popleft()
                if kind == "run":
                    payload()
                elif kind == "record":
                    payload.done = True


class NoWaitRuntime(SimRuntime):
    def wait(self, d, stream, ev):
        pass


@pytest.mark.usefixtures("torch_tile_kernels")
class TestSimulatedOOCScheduler:
    SIM_CONFIGS = [
        # (n, block sizes, simulated GPUs)
        pytest.param(40, [40], 1, id="1block-1gpu"),
        pytest.param(40, [15, 25], 3, id="more-gpus-than-blocks"),
        pytest.param(60, [20, 20, 20], 1, id="3blocks-1gpu"),
        pytest.param(100, [17, 17, 17, 17, 16, 16], 2, id="6blocks-2gpu"),
        pytest.param(97, [10, 11, 12, 9, 13, 14, 8, 10, 10], 3, id="uneven-9blocks-3gpu"),
        pytest.param(50, [10, 10, 10, 10, 10], 4, id="5blocks-4gpu"),
    ]

    @pytest.mark.parametrize("n,block_sizes,num_devices", SIM_CONFIGS)
    @pytest.mark.parametrize("work_slots", [1, 3])
    def test_schedule_random_orders(self, n, block_sizes, num_devices, work_slots):
        for seed in range(5):
            A, chol_ref, other_tri = make_problem(n, seed=seed)
            _potrf_schedule(
                A,
                block_sizes,
                SimRuntime(num_devices, seed=seed),  # type: ignore
                work_slots,
            )
            assert_factorized(A, chol_ref, other_tri, is_upper=False, other_zeroed=False)

    def test_schedule_not_positive_definite(self):
        A, _, _ = make_problem(60)
        A[37, 37] = -1e4  # leading minors up to order 37 stay positive definite
        with pytest.raises(RuntimeError, match="leading minor of order 38 is not positive definite"):
            _potrf_schedule(
                A,
                [20, 20, 20],
                SimRuntime(2, seed=0),  # type: ignore
                work_slots=2,
            )

    def test_simulator_catches_missing_waits(self):
        """simulator detects a schedule without cross-stream synchronization"""
        failures = 0
        for seed in range(5):
            A, chol_ref, other_tri = make_problem(100, seed=seed)
            try:
                _potrf_schedule(A, [17, 17, 17, 17, 16, 16], NoWaitRuntime(2, seed=seed), 2)  # type: ignore
                assert_factorized(A, chol_ref, other_tri, is_upper=False, other_zeroed=False)
            except (AssertionError, RuntimeError):
                failures += 1
        assert failures == 5


class TestOOCDispatcher:
    A100 = {torch.float32: MeasuredHardware(20.5e12, 14.8e9), torch.float64: MeasuredHardware(19e12, 14.8e9)}

    @pytest.mark.parametrize(
        "n,num_devices,dtype,num_blocks",
        [
            (25000, 4, torch.float32, 8),
            (50000, 3, torch.float64, 9),
            (50000, 4, torch.float32, 12),
            (100000, 4, torch.float32, 16),
        ],
    )
    def test_choose_block_sizes_a100(self, n, num_devices, dtype, num_blocks):
        """block counts measured to be the fastest on A100s"""
        block_sizes = timed_block_sizes(n, num_devices, dtype, n, self.A100[dtype], work_slots=2)
        assert len(block_sizes) == num_blocks
        assert sum(block_sizes) == n

    def test_choose_block_sizes_limits(self):
        block_sizes = timed_block_sizes(50000, 4, torch.float32, 2000, self.A100[torch.float32], work_slots=2)
        assert max(block_sizes) <= 2000
        assert len(block_sizes) % 4 == 0
        assert sum(block_sizes) == 50000
        assert timed_block_sizes(3, 4, torch.float32, 3, self.A100[torch.float32], work_slots=2) == [1, 1, 1]
        assert timed_block_sizes(900, 1, torch.float64, 900, self.A100[torch.float64], work_slots=2) == [900]

    def test_choose_block_sizes_follows_hardware(self):
        """slower copies, relative to computation, call for larger tiles"""
        fast = timed_block_sizes(50000, 2, torch.float32, 50000, MeasuredHardware(20e12, 50e9), work_slots=2)
        slow = timed_block_sizes(50000, 2, torch.float32, 50000, MeasuredHardware(20e12, 5e9), work_slots=2)
        assert len(slow) < len(fast)
