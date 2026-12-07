"""Tests for the PyTorch multi-GPU Cholesky in ``falkon/ooc_ops/parallel_potrf.py``.

The CPU tests run the real schedule on a simulated runtime: each stream is a queue, and the queued work runs in
random orders that respect only what CUDA guarantees (order within a stream, and event waits). A missing
dependency between streams or GPUs then shows up as a wrong factor, whatever the timing of a real machine.
The CUDA tests run the same schedule on GPUs.
"""

import collections
import random
import types

import pytest
import torch

from falkon.ooc_ops.ooc_utils import calc_block_sizes
from falkon.ooc_ops.parallel_potrf import (
    STREAM_MODES,
    PotrfHardware,
    _block_owners,
    _potrf_schedule,
    _stream_roles,
    choose_block_sizes,
    measure_potrf_hardware,
    parallel_potrf,
    parallel_potrf_runner,
    potrf_max_block_size,
)
from falkon.options import FalkonOptions
from falkon.tests.conftest import memory_checker
from falkon.tests.gen_random import gen_random_pd
from falkon.utils import decide_cuda

TOL = {torch.float32: 1e-5, torch.float64: 1e-12}

GPU_PARAMS = [
    pytest.param(1, marks=pytest.mark.skipif(torch.cuda.device_count() < 1, reason="Needs 1 GPUs.")),
    pytest.param(2, marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs 2 GPUs.")),
]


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

    def __init__(self, num_devices: int, stream_mode: str, seed: int, max_burst: int = 6):
        self.num_devices = num_devices
        self._roles = [_stream_roles(stream_mode, lambda prio: _SimStream()) for _ in range(num_devices)]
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

    def copy(self, d, stream, dst, src):
        stream.queue.append(("run", lambda: dst.copy_(src)))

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


def make_problem(n, dtype=torch.float64, seed=0):
    """Column-major matrix whose lower triangle is SPD and whose strict upper triangle is data to preserve."""
    A = gen_random_pd(n, dtype=dtype, F=True, seed=seed)
    L_ref = torch.linalg.cholesky(A)
    upper = torch.triu(A, 1)
    return A, L_ref, upper


def assert_factorized(A, L_ref, upper):
    torch.testing.assert_close(A.tril(), L_ref, rtol=TOL[A.dtype], atol=TOL[A.dtype])
    assert torch.equal(A.triu(1), upper), "the strict upper triangle was modified"


# ---------------------------------------------------------------------------------------------------------------
# Schedule tests on the simulated runtime (CPU only)
# ---------------------------------------------------------------------------------------------------------------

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
@pytest.mark.parametrize("stream_mode", STREAM_MODES)
@pytest.mark.parametrize("work_slots", [1, 3])
def test_schedule_random_orders(n, block_sizes, num_devices, stream_mode, work_slots):
    for seed in range(5):
        A, L_ref, upper = make_problem(n, seed=seed)
        _potrf_schedule(
            A,
            block_sizes,
            SimRuntime(num_devices, stream_mode, seed=seed),  # type: ignore
            work_slots,
        )
        assert_factorized(A, L_ref, upper)


@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_schedule_not_positive_definite(stream_mode):
    A, _, _ = make_problem(60)
    A[37, 37] = -1e4  # leading minors up to order 37 stay positive definite
    with pytest.raises(RuntimeError, match="leading minor of order 38 is not positive definite"):
        _potrf_schedule(A, [20, 20, 20], SimRuntime(2, stream_mode, seed=0), work_slots=2)


@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_simulator_catches_missing_waits(stream_mode):
    """simulator detects a schedule without cross-stream synchronization"""

    class NoWaitRuntime(SimRuntime):
        def wait(self, d, stream, ev):
            pass

    failures = 0
    for seed in range(5):
        A, L_ref, junk = make_problem(100, seed=seed)
        try:
            _potrf_schedule(A, [17, 17, 17, 17, 16, 16], NoWaitRuntime(2, stream_mode, seed=seed), 2)
            assert_factorized(A, L_ref, junk)
        except (AssertionError, RuntimeError):
            failures += 1
    assert failures == 5


def test_block_owners():
    assert _block_owners(8, 3) == [0, 1, 2, 2, 1, 0, 0, 1]
    assert _block_owners(3, 1) == [0, 0, 0]
    assert _block_owners(2, 4) == [0, 1]


A100 = {torch.float32: PotrfHardware(20.5e12, 14.8e9), torch.float64: PotrfHardware(19e12, 14.8e9)}


@pytest.mark.parametrize(
    "n,num_devices,dtype,num_blocks",
    [
        (25000, 4, torch.float32, 8),
        (50000, 3, torch.float64, 9),
        (50000, 4, torch.float32, 12),
        (100000, 4, torch.float32, 16),
    ],
)
def test_choose_block_sizes_a100(n, num_devices, dtype, num_blocks):
    """block counts measured to be the fastest on A100s"""
    block_sizes = choose_block_sizes(n, num_devices, dtype, n, A100[dtype])
    assert len(block_sizes) == num_blocks
    assert sum(block_sizes) == n


def test_choose_block_sizes_limits():
    block_sizes = choose_block_sizes(50000, 4, torch.float32, 2000, A100[torch.float32])
    assert max(block_sizes) <= 2000
    assert len(block_sizes) % 4 == 0
    assert sum(block_sizes) == 50000
    assert choose_block_sizes(3, 4, torch.float32, 3, A100[torch.float32]) == [1, 1, 1]
    assert choose_block_sizes(1000, 1, torch.float64, 1000, A100[torch.float64]) == [1000]


def test_choose_block_sizes_follows_hardware():
    """slower copies, relative to computation, call for larger tiles"""
    fast = choose_block_sizes(50000, 2, torch.float32, 50000, PotrfHardware(20e12, 50e9))
    slow = choose_block_sizes(50000, 2, torch.float32, 50000, PotrfHardware(20e12, 5e9))
    assert len(slow) < len(fast)


def test_requires_cuda_python(monkeypatch):
    from falkon.ooc_ops import parallel_potrf as module

    monkeypatch.setattr(module, "cudart", None)
    with pytest.raises(ImportError, match="cuda-python"):
        module.parallel_potrf(torch.eye(4).T, [2, 2], [0])


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("num_gpus", GPU_PARAMS)
@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_cuda_matches_reference(dtype, num_gpus, stream_mode):
    n = 1500
    A, L_ref, junk = make_problem(n, dtype)
    A = A.pin_memory()
    block_sizes = calc_block_sizes(300, num_gpus, n, 1)
    parallel_potrf(A, block_sizes, list(range(num_gpus)), stream_mode=stream_mode)
    assert_factorized(A, L_ref, junk)


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("num_gpus", GPU_PARAMS)
def test_cuda_not_positive_definite(num_gpus):
    A, _, _ = make_problem(600)
    A[437, 437] = -1e4
    with pytest.raises(RuntimeError, match="leading minor of order 438 is not positive definite"):
        parallel_potrf(A, [150] * 4, list(range(num_gpus)))


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("num_gpus", GPU_PARAMS)
@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_runner_respects_memory_budget(num_gpus, stream_mode):
    n, budget = 2000, 8 * 2**20  # the matrix alone takes 32MB
    opt = FalkonOptions(max_gpu_mem=budget)
    gpu_info = [types.SimpleNamespace(Id=d, actual_free_mem=budget * 0.9) for d in range(num_gpus)]
    extra = {}
    for d in range(torch.cuda.device_count()):
        if d < num_gpus:
            extra[d] = 8 * 2**20 if torch.cuda.get_device_capability(d)[0] < 9 else 32 * 2**20
            if stream_mode == "full":
                extra[d] *= 2
        else:
            extra[d] = 0
    assert potrf_max_block_size(n, budget / 8, work_slots=2) < n // 4  # several blocks
    # min_blocks=1: the largest blocks that fit, which use all the memory budget
    # Check 1: if extra is not large enough, mem test fails
    A, L_ref, upper = make_problem(n)
    A = A.pin_memory()
    with pytest.raises(MemoryError):
        extra_too_low = {k: max(0, v - 2 * 2**20) for k, v in extra.items()}
        with memory_checker(opt, extra_mem=extra_too_low, check_cpu=False) as new_opt:
            parallel_potrf_runner(A, new_opt, gpu_info, min_blocks=1, work_slots=2, stream_mode=stream_mode)
    # Check 2: if extra is correct, mem test passes
    A, L_ref, upper = make_problem(n)
    A = A.pin_memory()
    with memory_checker(opt, extra_mem=extra, check_cpu=False) as new_opt:
        parallel_potrf_runner(A, new_opt, gpu_info, min_blocks=1, work_slots=2, stream_mode=stream_mode)
    assert_factorized(A, L_ref, upper)

    # start = {}
    # for d in range(num_gpus):
    #     torch.cuda.reset_peak_memory_stats(d)
    #     start[d] = torch.cuda.memory_allocated(d)
    # parallel_potrf_runner(A, FalkonOptions(), gpu_info, work_slots=2, stream_mode=stream_mode)
    # for d in range(num_gpus):
    #     used = torch.cuda.max_memory_allocated(d) - start[d]
    #     assert used <= budget, f"GPU {d} used {used / 2**20:.1f}MB, budget {budget / 2**20:.1f}MB"


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("num_gpus", GPU_PARAMS)
def test_measure_potrf_hardware(num_gpus):
    hw = measure_potrf_hardware(tuple(range(num_gpus)), torch.float32, 1024)
    assert 1e11 < hw.gemm_flops < 1e16
    assert 1e8 < hw.copy_bandwidth < 1e12


@pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
@pytest.mark.parametrize("num_gpus", GPU_PARAMS)
def test_runner_chooses_blocks(num_gpus):
    """default path: block sizes from the measured hardware"""
    A, L_ref, upper = make_problem(3000)
    A = A.pin_memory()
    gpu_info = [types.SimpleNamespace(Id=d, actual_free_mem=2**30) for d in range(num_gpus)]
    parallel_potrf_runner(A, FalkonOptions(), gpu_info)
    assert_factorized(A, L_ref, upper)
