import importlib.util
import itertools

import pytest
import torch

import falkon.la_helpers.manhattan as manhattan
from falkon.la_helpers import manhattan_dist
from falkon.utils import decide_cuda

has_cuda = decide_cuda()
has_numba = importlib.util.find_spec("numba") is not None
has_triton = importlib.util.find_spec("triton") is not None
cuda_mark = pytest.mark.skipif(not has_cuda, reason="No GPU found.")
triton_mark = pytest.mark.skipif(not has_triton, reason="triton not installed (needed on CUDA)")
# Devices for tests which go through the kernels of `manhattan_dist`.
DEVICES = [pytest.param("cpu"), pytest.param("cuda", marks=[cuda_mark, triton_mark])]

# (r1, r2, m): testing partial tiles
SHAPES = [(1, 1, 1), (20, 5, 3), (150, 70, 13), (33, 130, 64)]
LAYOUTS = ["C", "F", "S"]
DTYPES = [torch.float32, torch.float64]


def _as_3d(fn):
    def wrapped(x1, x2, out):
        if x1.dim() == 2:
            fn(x1[None], x2[None], out[None])
        else:
            fn(x1, x2, out)
        return out

    return wrapped


BACKENDS = [
    pytest.param((manhattan_dist, "cpu"), id="dispatch-cpu"),
    pytest.param((_as_3d(manhattan.cpu_manhattan_dist), "cpu"), id="numba"),
    pytest.param((manhattan_dist, "cuda"), id="dispatch-cuda", marks=[cuda_mark, triton_mark]),
    pytest.param((_as_3d(manhattan.triton_manhattan_dist), "cuda"), id="triton", marks=[cuda_mark, triton_mark]),
]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


def with_layout(t: torch.Tensor, layout: str) -> torch.Tensor:
    """A copy of `t` whose last two dimensions are row-major (C), column-major (F) or strided in both (S)."""
    if layout == "C":
        return t.contiguous()
    if layout == "F":
        return t.transpose(-2, -1).contiguous().transpose(-2, -1)
    big = torch.zeros(*t.shape[:-2], 2 * t.shape[-2], 3 * t.shape[-1], dtype=t.dtype, device=t.device)
    view = big[..., ::2, ::3]
    view.copy_(t)
    return view


def reference(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x1.double(), x2.double(), p=1)


def check_close(actual: torch.Tensor, expected: torch.Tensor, m: int):
    if actual.dtype == torch.float32:
        rtol, atol = 1e-5, 1e-5 * max(m, 1)
    else:
        rtol, atol = 1e-12, 1e-12 * max(m, 1)
    torch.testing.assert_close(actual.double().cpu(), expected.cpu(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [None, 3])
@pytest.mark.parametrize("r1,r2,m", SHAPES)
@pytest.mark.parametrize("l1,l2,lo", list(itertools.product(LAYOUTS, repeat=3)))
def test_layouts(backend, dtype, batch, r1, r2, m, l1, l2, lo):
    fn, device = backend
    g = torch.Generator().manual_seed(r1 * 1000 + r2 * 10 + m)
    bdim = () if batch is None else (batch,)
    x1 = torch.randn(*bdim, r1, m, generator=g, dtype=dtype).to(device)
    x2 = torch.randn(*bdim, r2, m, generator=g, dtype=dtype).to(device)
    out = with_layout(torch.full((*bdim, r1, r2), float("nan"), dtype=dtype, device=device), lo)
    out_strides = out.stride()

    res = fn(with_layout(x1, l1), with_layout(x2, l2), out)

    assert res is out
    assert out.stride() == out_strides
    check_close(out, reference(x1, x2), m)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["C", "F"])
def test_out_none_keeps_layout(device, layout):
    x1 = with_layout(torch.randn(20, 4, dtype=torch.float64, device=device), layout)
    x2 = torch.randn(9, 4, dtype=torch.float64, device=device)
    res = manhattan_dist(x1, x2)
    assert res.shape == (20, 9)
    expected_strides = (9, 1) if layout == "C" else (1, 20)
    assert res.stride() == expected_strides
    check_close(res, reference(x1, x2), 4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[cuda_mark])])
def test_no_features(device):
    out = torch.full((3, 2), 5.0, device=device)
    res = manhattan_dist(torch.randn(3, 0, device=device), torch.randn(2, 0, device=device), out)
    assert res is out
    assert (out == 0).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[cuda_mark])])
@pytest.mark.parametrize("r1,r2", [(0, 2), (3, 0), (0, 0)])
def test_empty(device, r1, r2):
    res = manhattan_dist(torch.randn(r1, 3, device=device), torch.randn(r2, 3, device=device))
    assert res.shape == (r1, r2)
    res = manhattan_dist(torch.randn(2, r1, 3, device=device), torch.randn(2, r2, 3, device=device))
    assert res.shape == (2, r1, r2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[cuda_mark])])
def test_gradients(device):
    x1 = torch.randn(6, 3, dtype=torch.float64, device=device, requires_grad=True)
    x2 = torch.randn(5, 3, dtype=torch.float64, device=device, requires_grad=True)
    torch.autograd.gradcheck(lambda a, b: manhattan_dist(a, b), (x1, x2))
    # Only one input requiring gradients
    x2_nograd = x2.detach()
    torch.autograd.gradcheck(lambda a: manhattan_dist(a, x2_nograd), (x1,))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[cuda_mark])])
def test_grad_inputs_with_out(device):
    x1 = torch.randn(6, 3, dtype=torch.float64, device=device, requires_grad=True)
    x2 = torch.randn(5, 3, dtype=torch.float64, device=device)
    out = torch.empty(6, 5, dtype=torch.float64, device=device)
    res = manhattan_dist(x1, x2, out)
    assert res is out
    check_close(out.detach(), reference(x1.detach(), x2), 3)
    (g,) = torch.autograd.grad(res.sum(), x1)
    expected = torch.sign(x1.detach()[:, None, :] - x2[None, :, :]).sum(1)
    torch.testing.assert_close(g, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_no_grad_mode(device):
    x1 = torch.randn(6, 3, dtype=torch.float64, device=device, requires_grad=True)
    x2 = torch.randn(5, 3, dtype=torch.float64, device=device, requires_grad=True)
    with torch.no_grad():
        res = manhattan_dist(x1, x2)
    assert not res.requires_grad
    check_close(res, reference(x1.detach(), x2.detach()), 3)


@pytest.mark.parametrize(
    "x1_shape,x2_shape,out_shape,match",
    [
        ((5,), (4, 3), None, "2D and 3D"),
        ((2, 2, 5, 3), (4, 3), None, "2D and 3D"),
        ((5, 3), (2, 4, 3), None, "same number of dimensions"),
        ((5, 3), (4, 2), None, "same number of columns"),
        ((2, 5, 3), (3, 4, 3), None, "same batch dimension"),
        ((5, 3), (4, 3), (4, 5), "Output shape"),
        ((2, 5, 3), (2, 4, 3), (5, 4), "Output shape"),
    ],
)
def test_shape_errors(x1_shape, x2_shape, out_shape, match):
    out = None if out_shape is None else torch.empty(out_shape)
    with pytest.raises(RuntimeError, match=match):
        manhattan_dist(torch.randn(x1_shape), torch.randn(x2_shape), out)


def test_dtype_errors():
    x1 = torch.randn(5, 3, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="same device and dtype"):
        manhattan_dist(x1, torch.randn(4, 3, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="out must have the same device and dtype"):
        manhattan_dist(x1, torch.randn(4, 3, dtype=torch.float64), torch.empty(5, 4, dtype=torch.float32))


@cuda_mark
def test_device_errors():
    x1 = torch.randn(5, 3)
    with pytest.raises(RuntimeError, match="same device and dtype"):
        manhattan_dist(x1, torch.randn(4, 3, device="cuda"))
    with pytest.raises(RuntimeError, match="out must have the same device and dtype"):
        manhattan_dist(x1, torch.randn(4, 3), torch.empty(5, 4, device="cuda"))


@cuda_mark
@triton_mark
@pytest.mark.parametrize("batch", [None, 3])
@pytest.mark.parametrize("l1,l2,lo", list(itertools.product(LAYOUTS, repeat=3)))
def test_no_extra_memory_cuda(batch, l1, l2, lo):
    """On CUDA, with `out` given, nothing is allocated on the GPU."""
    bdim = () if batch is None else (batch,)
    x1 = with_layout(torch.randn(*bdim, 150, 13, dtype=torch.float32, device="cuda"), l1)
    x2 = with_layout(torch.randn(*bdim, 70, 13, dtype=torch.float32, device="cuda"), l2)
    out = with_layout(torch.full((*bdim, 150, 70), float("nan"), dtype=torch.float32, device="cuda"), lo)
    manhattan_dist(x1, x2, out)  # warm-up: compiles the kernel
    torch.cuda.synchronize()

    out.fill_(float("nan"))
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    manhattan_dist(x1, x2, out)
    torch.cuda.synchronize()

    assert torch.cuda.max_memory_allocated() == mem_before
    assert torch.cuda.memory_allocated() == mem_before
    check_close(out, reference(x1, x2), 13)
