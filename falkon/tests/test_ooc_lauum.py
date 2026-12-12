import dataclasses

import numpy as np
import pytest
import scipy.linalg.lapack as scll
import torch

from falkon.ooc_ops.ooc_utils import calc_block_sizes3
from falkon.options import FalkonOptions
from falkon.tests.conftest import fix_mat, memory_checker
from falkon.utils import decide_cuda
from falkon.mmv_ops.utils import get_cublas_extra_mem
from falkon.utils.helpers import sizeof_dtype
from falkon.utils.tensor_helpers import move_tensor

if decide_cuda():
    from falkon.c_ext import lauum_cuda
    from falkon.ooc_ops.ooc_lauum import gpu_lauum


class TestBlockSizeCalculator:
    def test_small_edge(self):
        assert calc_block_sizes3(max_block_size=1, num_devices=4, num_rows=3) == [1, 1, 1]
        assert calc_block_sizes3(max_block_size=1, num_devices=5, num_rows=1) == [1]

    def test_small(self):
        assert calc_block_sizes3(max_block_size=10000, num_devices=2, num_rows=100) == [100]
        assert calc_block_sizes3(max_block_size=5, num_devices=2, num_rows=10) == [5, 5]
        assert calc_block_sizes3(max_block_size=6, num_devices=3, num_rows=10) == [4, 3, 3]

    def test_edge_preferred(self):
        assert calc_block_sizes3(max_block_size=10000, num_devices=2, num_rows=3068) == [1534, 1534]
        assert calc_block_sizes3(max_block_size=10000, num_devices=1, num_rows=7000) == [7000]
        assert calc_block_sizes3(max_block_size=10000, num_devices=1, num_rows=7001) == [3501, 3500]

    def test_max_block_size(self):
        assert calc_block_sizes3(max_block_size=50, num_devices=1, num_rows=101) == [34, 34, 33]
        assert calc_block_sizes3(max_block_size=50, num_devices=2, num_rows=101) == [26, 25, 25, 25]
        assert calc_block_sizes3(max_block_size=10000, num_devices=1, num_rows=10000) == [5000, 5000]

    def test_large(self):
        assert calc_block_sizes3(max_block_size=50000, num_devices=1, num_rows=50000) == [
            6250,
            6250,
            6250,
            6250,
            6250,
            6250,
            6250,
            6250,
        ]
        assert calc_block_sizes3(max_block_size=50000, num_devices=6, num_rows=50000) == [
            4167,
            4167,
            4167,
            4167,
            4167,
            4167,
            4167,
            4167,
            4166,
            4166,
            4166,
            4166,
        ]


# Size of test matrix
N = 1536


@pytest.fixture(scope="module")
def matrix():
    # Output matrix in F-order
    np.random.seed(233)
    return np.random.random((N, N)).T


@pytest.fixture(scope="module")
def get_mat(matrix):
    def getter(order, dtype, device="cpu"):
        return fix_mat(matrix, dtype=dtype, order=order, copy=True, device=device)

    return getter


@pytest.fixture(scope="module")
def expected_upper(matrix):
    return scll.dlauum(matrix, lower=0, overwrite_c=False)[0]


@pytest.fixture(scope="module")
def expected_lower(matrix):
    return scll.dlauum(matrix, lower=1, overwrite_c=False)[0]


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
class TestOOCLauum:
    rtol = {np.float64: 1e-12, np.float32: 1e-5}
    max_mem = 4 * 2**20
    basic_opt = FalkonOptions(compute_arch_speed=False, use_cpu=False, max_gpu_mem=max_mem)

    @pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_no_overwrite(self, dtype, order, get_mat, expected_lower, expected_upper, device):
        omat = get_mat(order=order, dtype=dtype)
        mat = get_mat(order=order, dtype=dtype, device=device)

        # For cuda inputs we must add to available GPU memory the amount used by the
        # input matrix, since overwrite=False and a full copy must be performed.
        mgpu_slack = get_cublas_extra_mem()
        if device.startswith("cuda"):
            mgpu_slack += mat.shape[0] ** 2 * sizeof_dtype(mat.dtype)
        print(f"Total slack {mgpu_slack / 2**20}MB   Mat size: {mat.shape}")

        with memory_checker(self.basic_opt, extra_mem=mgpu_slack) as new_opt:
            act_up = gpu_lauum(mat, upper=True, overwrite=False, opt=new_opt)
            np.testing.assert_allclose(expected_upper, act_up.cpu().numpy(), rtol=self.rtol[dtype])
        np.testing.assert_allclose(omat, mat.cpu())

        with memory_checker(self.basic_opt, extra_mem=mgpu_slack) as new_opt:
            act_lo = gpu_lauum(mat, upper=False, overwrite=False, opt=new_opt)
            np.testing.assert_allclose(expected_lower, act_lo.cpu().numpy(), rtol=self.rtol[dtype])
        np.testing.assert_allclose(omat, mat.cpu())

    @pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_diff_blk_sizes(self, dtype, order, get_mat, device):
        mat = get_mat(order=order, dtype=dtype, device=device)

        # For cuda inputs we must add to available GPU memory the amount used by the
        # input matrix, since overwrite=False and a full copy must be performed.
        mgpu_slack = get_cublas_extra_mem()
        if device.startswith("cuda"):
            mgpu_slack = mat.shape[0] ** 2 * sizeof_dtype(mat.dtype)

        opt_v1 = dataclasses.replace(self.basic_opt, max_gpu_mem=2 * 2**20 + mgpu_slack)
        act_up_v1 = gpu_lauum(mat, upper=True, overwrite=False, opt=opt_v1)
        opt_v2 = dataclasses.replace(self.basic_opt, max_gpu_mem=4 * 2**20 + mgpu_slack)
        act_up_v2 = gpu_lauum(mat, upper=True, overwrite=False, opt=opt_v2)
        opt_v3 = dataclasses.replace(self.basic_opt, max_gpu_mem=6 * 2**20 + mgpu_slack)
        act_up_v3 = gpu_lauum(mat, upper=True, overwrite=False, opt=opt_v3)

        np.testing.assert_allclose(act_up_v3.cpu().numpy(), act_up_v1.cpu().numpy(), rtol=self.rtol[dtype])
        np.testing.assert_allclose(act_up_v3.cpu().numpy(), act_up_v2.cpu().numpy(), rtol=self.rtol[dtype])

    @pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_overwrite(self, dtype, order, get_mat, expected_lower, expected_upper, device):
        mat = get_mat(order=order, dtype=dtype, device=device)
        mgpu_slack = get_cublas_extra_mem()
        with memory_checker(self.basic_opt, extra_mem=mgpu_slack) as new_opt:
            act_up = gpu_lauum(mat, upper=True, overwrite=True, opt=new_opt)
        np.testing.assert_allclose(expected_upper, act_up.cpu().numpy(), rtol=self.rtol[dtype])

        mat = get_mat(order=order, dtype=dtype, device=device)
        with memory_checker(self.basic_opt) as new_opt:
            act_lo = gpu_lauum(mat, upper=False, overwrite=True, opt=new_opt)
        np.testing.assert_allclose(expected_lower, act_lo.cpu().numpy(), rtol=self.rtol[dtype])

    @pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_write_opposite(self, dtype, order, get_mat, expected_lower, expected_upper, device):
        omat = get_mat(order=order, dtype=dtype)
        mat = get_mat(order=order, dtype=dtype, device=device)

        mgpu_slack = get_cublas_extra_mem() + mat.shape[0] ** 2 * sizeof_dtype(mat.dtype)
        with memory_checker(self.basic_opt, extra_mem=mgpu_slack) as new_opt:
            act_up = gpu_lauum(mat, upper=True, overwrite=False, write_opposite=True, opt=new_opt)
        act_up = act_up.cpu()
        np.testing.assert_allclose(np.triu(omat, k=1), np.triu(act_up.numpy(), k=1), rtol=self.rtol[dtype])
        np.testing.assert_allclose(np.tril(act_up.numpy()), np.triu(expected_upper).T, rtol=self.rtol[dtype])

        mat = get_mat(order=order, dtype=dtype, device=device)
        with memory_checker(self.basic_opt) as new_opt:
            act_lo = gpu_lauum(mat, upper=False, overwrite=True, write_opposite=True, opt=new_opt)
            torch.cuda.synchronize()
        act_lo = act_lo.cpu()
        np.testing.assert_allclose(np.tril(omat, k=-1), np.tril(act_lo.numpy(), k=-1), rtol=self.rtol[dtype])
        np.testing.assert_allclose(np.triu(act_lo.numpy()), np.tril(expected_lower).T, rtol=self.rtol[dtype])


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.full())])
@pytest.mark.parametrize("lower", [True, False], ids=["lower", "upper"])
class TestLauumKernel:
    rtol = {np.float64: 1e-12, np.float32: 1e-5}

    def test_lauum(self, dtype, get_mat, expected_lower, expected_upper, lower):
        device = torch.device("cuda:0")

        mat = get_mat(order="F", dtype=dtype)
        gpu_in = move_tensor(mat, device)
        gpu_out = move_tensor(mat, device)
        gpu_out.fill_(0.0)

        # Run on the GPU
        lauum_cuda(n=mat.shape[0], A=gpu_in, lda=gpu_in.stride(1), B=gpu_out, ldb=gpu_out.stride(1), lower=lower)
        torch.cuda.synchronize(device)

        # Compare outputs and print timing info
        if lower:
            np.testing.assert_allclose(np.tril(expected_lower), gpu_out.cpu().numpy(), rtol=self.rtol[dtype])
        else:
            np.testing.assert_allclose(np.triu(expected_upper), gpu_out.cpu().numpy(), rtol=self.rtol[dtype])

    @pytest.mark.full
    def test_strided(self, dtype, get_mat, expected_lower, expected_upper, lower):
        device = torch.device("cuda:0")

        mat = get_mat(order="F", dtype=dtype)
        gpu_in = move_tensor(mat, device)
        gpu_in_strided = torch.cat([gpu_in, torch.zeros(gpu_in.shape[0], 10, device=device, dtype=gpu_in.dtype)], 1).T
        gpu_in_strided = gpu_in_strided[: gpu_in.shape[0], : gpu_in.shape[0]]
        gpu_in_strided.copy_(gpu_in)
        gpu_out = move_tensor(mat, device)
        gpu_out_strided = torch.cat(
            [gpu_out, torch.zeros(gpu_out.shape[0], 10, device=device, dtype=gpu_in.dtype)], 1
        ).T
        gpu_out_strided = gpu_out_strided[: gpu_out.shape[0], : gpu_out.shape[0]]
        gpu_out_strided.fill_(0.0)

        # Run on the GPU
        lauum_cuda(
            n=gpu_in.shape[0],
            A=gpu_in_strided,
            lda=gpu_in_strided.stride(1),
            B=gpu_out_strided,
            ldb=gpu_out_strided.stride(1),
            lower=lower,
        )
        torch.cuda.synchronize(device)

        # Compare outputs and print timing info
        if lower:
            np.testing.assert_allclose(np.tril(expected_lower), gpu_out_strided.cpu().numpy(), rtol=self.rtol[dtype])
        else:
            np.testing.assert_allclose(np.triu(expected_upper), gpu_out_strided.cpu().numpy(), rtol=self.rtol[dtype])


if __name__ == "__main__":
    pytest.main()


# ---------------------------------------------------------------------------------------------------------------
# The multi-GPU schedule, run on the CPU with a simulated runtime and a CPU stand-in for lauum_cuda
# ---------------------------------------------------------------------------------------------------------------


def _cm(t, rows, cols, ld):
    """The column-major (rows x cols) matrix with leading dimension ``ld`` at t's first element, as cuBLAS sees it."""
    return t.as_strided((rows, cols), (1, ld))


def _write_triangle(c, value, upper):
    mask = torch.ones_like(c, dtype=torch.bool)
    mask = mask.triu() if upper else mask.tril()
    c.copy_(torch.where(mask, value, c))


def _sim_lauum(n, A, lda, B, ldb, lower):
    a = _cm(A, n, n, lda)
    value = a.tril().T @ a.tril() if lower else a.triu() @ a.triu().T
    _write_triangle(_cm(B, n, n, ldb), value, upper=not lower)


class TestSimulatedLauumSchedule:
    CONFIGS = [
        # (n, block sizes, simulated GPUs)
        pytest.param(40, [40], 1, id="1block"),
        pytest.param(60, [20, 20, 20], 1, id="3blocks-1gpu"),
        pytest.param(40, [15, 25], 3, id="more-gpus-than-blocks"),
        pytest.param(100, [17, 17, 17, 17, 16, 16], 2, id="6blocks-2gpu"),
        pytest.param(97, [10, 11, 12, 9, 13, 14, 8, 10, 10], 3, id="uneven-9blocks-3gpu"),
        pytest.param(31, [1, 7, 1, 10, 1, 11], 2, id="blocks-of-1"),
    ]

    @pytest.fixture(autouse=True)
    def sim_kernels(self, monkeypatch):
        import falkon.ooc_ops.parallel_lauum as pl

        monkeypatch.setattr(pl, "lauum_cuda", _sim_lauum)

    @staticmethod
    def run(n, block_sizes, num_devices, order, write_opposite, in_core, seed, runtime_cls=None, double_buffer=True):
        from falkon.ooc_ops.parallel_lauum import _lauum_schedule
        from falkon.tests.test_ooc_potrf import SimRuntime

        g = torch.Generator().manual_seed(seed)
        A = torch.rand(n, n, generator=g, dtype=torch.float64)
        if order == "F":
            A = A.T.contiguous().T
        A0 = A.clone()
        expected = A0.tril().T @ A0.tril()
        rt = (runtime_cls or SimRuntime)(1 if in_core else num_devices, seed=seed)
        _lauum_schedule(
            A, block_sizes, rt, write_opposite=write_opposite, in_core=in_core, double_buffer=double_buffer
        )
        rt.finish()
        return A, A0, expected

    @pytest.mark.parametrize("n,block_sizes,num_devices", CONFIGS)
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("write_opposite", [False, True], ids=["overwrite", "write_opposite"])
    @pytest.mark.parametrize(
        "in_core,double_buffer", [(False, False), (False, True), (True, False)], ids=["ooc", "ooc-2buf", "in_core"]
    )
    def test_random_orders(self, n, block_sizes, num_devices, order, write_opposite, in_core, double_buffer):
        for seed in range(4):
            A, A0, expected = self.run(
                n, block_sizes, num_devices, order, write_opposite, in_core, seed, double_buffer=double_buffer
            )
            if write_opposite:
                torch.testing.assert_close(A.triu(), expected.triu(), rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(A.tril(-1), A0.tril(-1), rtol=0, atol=0)
            else:
                torch.testing.assert_close(A.tril(), expected.tril(), rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(A.triu(1), A0.triu(1), rtol=0, atol=0)

    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize("double_buffer", [False, True])
    def test_simulator_catches_missing_waits(self, order, double_buffer):
        """without the waits between streams and GPUs the simulated runs go wrong"""
        from falkon.tests.test_ooc_potrf import SimRuntime

        class NoWaitRuntime(SimRuntime):
            def wait(self, d, stream, ev):
                pass

        failures = 0
        for seed in range(5):
            A, _, expected = self.run(
                100, [17, 17, 17, 17, 16, 16], 2, order, False, False, seed, runtime_cls=NoWaitRuntime,
                double_buffer=double_buffer,
            )
            if not torch.allclose(A.tril(), expected.tril(), rtol=1e-12, atol=1e-12):
                failures += 1
        assert failures == 5


class _TimedEvent:
    def __init__(self, time):
        self.time = time


class TimingRuntime:
    """Runtime stand-in that runs nothing and tracks when each stream would be busy.

    Copies take ``numel * copy_cost``, kernels ``kernel_cost``; a stream runs its work in order, and waiting on an
    event delays it until the event's time. ``makespan`` is when the last stream ends.
    """

    def __init__(self, num_devices, copy_cost, kernel_cost):
        from falkon.ooc_ops.ooc_potrf import _ROLES

        self.num_devices = num_devices
        self.copy_cost, self.kernel_cost = copy_cost, kernel_cost
        self._roles = [{r: [0.0] for r in _ROLES} for _ in range(num_devices)]  # one-element list: the clock

    def streams(self, d):
        return self._roles[d]

    def alloc(self, d, numel, dtype):
        return torch.zeros(numel, dtype=dtype)

    def launch(self, d, stream, fn):
        stream[0] += self.kernel_cost

    def copy(self, d, stream, dst, src):
        stream[0] += dst.numel() * self.copy_cost

    def record(self, stream):
        return _TimedEvent(stream[0])

    def wait(self, d, stream, ev):
        stream[0] = max(stream[0], ev.time)

    def makespan(self):
        return max(s[0] for roles in self._roles for s in roles.values())


@pytest.mark.parametrize("num_devices", [1, 2])
@pytest.mark.parametrize("write_opposite", [False, True])
def test_double_buffering_overlaps_loads(num_devices, write_opposite):
    """Out of core, with loads about as long as the computations, double buffering shortens the schedule."""
    from falkon.ooc_ops.parallel_lauum import _lauum_schedule

    n, block_sizes = 120, [15] * 8
    times = {}
    for double_buffer in (False, True):
        rt = TimingRuntime(num_devices, copy_cost=1.0, kernel_cost=15.0 * 105)  # a 105 x 15 column r: 1575
        _lauum_schedule(
            torch.zeros(n, n), block_sizes, rt, write_opposite=write_opposite, in_core=False,
            double_buffer=double_buffer,
        )
        times[double_buffer] = rt.makespan()
    assert times[True] < 0.85 * times[False], times
