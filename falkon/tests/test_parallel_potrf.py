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
from falkon.ooc_ops.parallel_potrf import STREAM_MODES, _potrf_schedule, _stream_roles
from falkon.options import FalkonOptions
from falkon.utils import decide_cuda


class _SimStream:
    def __init__(self):
        self.queue = collections.deque()


class _SimEvent:
    def __init__(self, stream):
        self.stream = stream
        self.done = False


class SimRuntime:
    """CPU stand-in for ``_CudaRuntime``. Work runs in ``finish``, in a random order allowed by the dependencies."""

    def __init__(self, num_devices: int, stream_mode: str, seed: int, max_burst: int = 6):
        self.num_devices = num_devices
        self._roles = [_stream_roles(stream_mode, lambda prio: _SimStream()) for _ in range(num_devices)]
        self.rng = random.Random(seed)
        self.max_burst = max_burst

    def streams(self, d):
        return self._roles[d]

    def alloc(self, d, numel, dtype):
        return torch.full((numel,), float("nan"), dtype=dtype)  # reading unwritten memory poisons the result

    def launch(self, d, stream, fn):
        stream.queue.append(("run", fn))

    def record(self, d, stream):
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
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, n, generator=g, dtype=torch.float64)
    S = X @ X.T + n * torch.eye(n, dtype=torch.float64)
    junk = torch.randn(n, n, generator=g, dtype=torch.float64).triu(1)
    A = (S.tril() + junk).to(dtype).T.contiguous().T
    return A, torch.linalg.cholesky(S), junk.to(dtype)


def assert_factorized(A, L_ref, junk, rtol):
    err = (A.tril().double() - L_ref).norm() / L_ref.norm()
    assert err < rtol, f"relative error {err:.2e} >= {rtol:.0e}"
    assert torch.equal(A.triu(1), junk), "the strict upper triangle was modified"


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
        A, L_ref, junk = make_problem(n, seed=seed)
        _potrf_schedule(A, block_sizes, SimRuntime(num_devices, stream_mode, seed=seed), work_slots)
        assert_factorized(A, L_ref, junk, rtol=1e-12)


@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_schedule_not_positive_definite(stream_mode):
    A, _, _ = make_problem(60)
    A[37, 37] = -1e4  # leading minors up to order 37 stay positive definite
    with pytest.raises(RuntimeError, match="leading minor of order 38 is not positive definite"):
        _potrf_schedule(A, [20, 20, 20], SimRuntime(2, stream_mode, seed=0), work_slots=2)


def test_simulator_catches_missing_waits():
    """The simulator must detect a schedule without cross-stream synchronization, or the tests above prove nothing."""

    class NoWaitRuntime(SimRuntime):
        def wait(self, d, stream, ev):
            pass

    failures = 0
    for seed in range(5):
        A, L_ref, junk = make_problem(100, seed=seed)
        try:
            _potrf_schedule(A, [17, 17, 17, 17, 16, 16], NoWaitRuntime(2, "full", seed=seed), 2)
            assert_factorized(A, L_ref, junk, rtol=1e-12)
        except (AssertionError, RuntimeError):
            failures += 1
    assert failures == 5


# ---------------------------------------------------------------------------------------------------------------
# CUDA tests
# ---------------------------------------------------------------------------------------------------------------

if decide_cuda():
    from falkon.ooc_ops.parallel_potrf import parallel_potrf, parallel_potrf_runner, potrf_max_block_size
    from falkon.utils.tensor_helpers import create_fortran

cuda_only = pytest.mark.skipif(not decide_cuda(), reason="No GPU found.")
TOL = {torch.float32: 1e-5, torch.float64: 1e-12}


def _num_gpus_param(n):
    return pytest.param(n, marks=pytest.mark.skipif(torch.cuda.device_count() < n, reason=f"Needs {n} GPUs."))


def _require_backend(backend):
    if backend == "cuda-python":
        try:
            from cuda.bindings import runtime  # noqa: F401
        except ImportError:
            pytest.importorskip("cuda.cudart", reason="cuda-python is not installed")


def pinned(A):
    out = create_fortran(A.shape, dtype=A.dtype, device="cpu", pin_memory=True)
    out.copy_(A)
    return out


@cuda_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("num_gpus", [_num_gpus_param(1), _num_gpus_param(2)])
@pytest.mark.parametrize("stream_mode", STREAM_MODES)
@pytest.mark.parametrize("copy_backend", ["cuda-python", "falkon"])
def test_cuda_matches_reference(dtype, num_gpus, stream_mode, copy_backend):
    _require_backend(copy_backend)
    n = 1500
    A, L_ref, junk = make_problem(n, dtype)
    A = pinned(A)
    block_sizes = calc_block_sizes(300, num_gpus, n, 1)
    parallel_potrf(A, block_sizes, list(range(num_gpus)), stream_mode=stream_mode, copy_backend=copy_backend)
    assert_factorized(A, L_ref, junk, rtol=TOL[dtype])


@cuda_only
def test_cuda_torch_copy_backend():
    A, L_ref, junk = make_problem(700)
    A = pinned(A)
    parallel_potrf(A, [200, 200, 300], [0], copy_backend="torch")
    assert_factorized(A, L_ref, junk, rtol=TOL[torch.float64])


@cuda_only
@pytest.mark.parametrize("num_gpus", [_num_gpus_param(1), _num_gpus_param(2)])
def test_cuda_not_positive_definite(num_gpus):
    A, _, _ = make_problem(600)
    A[437, 437] = -1e4
    with pytest.raises(RuntimeError, match="leading minor of order 438 is not positive definite"):
        parallel_potrf(pinned(A), [150] * 4, list(range(num_gpus)), copy_backend="falkon")


@cuda_only
@pytest.mark.parametrize("num_gpus", [_num_gpus_param(1), _num_gpus_param(2)])
def test_cuda_matches_cpp_kernel(num_gpus):
    from falkon.c_ext import parallel_potrf as cpp_parallel_potrf

    n = 1200
    A, _, _ = make_problem(n)
    block_sizes = calc_block_sizes(250, num_gpus, n, 1)
    starts = [sum(block_sizes[:i]) for i in range(len(block_sizes))]
    A_cpp = pinned(A)
    cpp_parallel_potrf(
        devices=list(range(num_gpus)),
        block_starts=starts,
        block_ends=[s + b for s, b in zip(starts, block_sizes)],
        block_sizes=block_sizes,
        block_devices=[i % num_gpus for i in range(len(block_sizes))],
        block_ids=list(range(len(block_sizes))),
        A=A_cpp,
    )
    A_torch = parallel_potrf(pinned(A), block_sizes, list(range(num_gpus)), copy_backend="falkon")
    torch.testing.assert_close(A_torch.tril(), A_cpp.tril(), rtol=1e-10, atol=1e-10)


@cuda_only
@pytest.mark.parametrize("num_gpus", [_num_gpus_param(1), _num_gpus_param(2)])
@pytest.mark.parametrize("stream_mode", STREAM_MODES)
def test_runner_respects_memory_budget(num_gpus, stream_mode):
    n, budget = 2000, 12 * 2**20  # the matrix alone takes 32MB
    A, L_ref, junk = make_problem(n)
    A = pinned(A)
    gpu_info = [types.SimpleNamespace(Id=d, actual_free_mem=budget) for d in range(num_gpus)]
    assert potrf_max_block_size(n, budget / 8, work_slots=2) < n // 4  # several blocks
    torch.cuda.synchronize()
    start = {}
    for d in range(num_gpus):
        torch.cuda.reset_peak_memory_stats(d)
        start[d] = torch.cuda.memory_allocated(d)
    parallel_potrf_runner(A, FalkonOptions(), gpu_info, work_slots=2, stream_mode=stream_mode, copy_backend="falkon")
    for d in range(num_gpus):
        used = torch.cuda.max_memory_allocated(d) - start[d]
        assert used <= budget, f"GPU {d} used {used / 2**20:.1f}MB, budget {budget / 2**20:.1f}MB"
    assert_factorized(A, L_ref, junk, rtol=1e-12)
