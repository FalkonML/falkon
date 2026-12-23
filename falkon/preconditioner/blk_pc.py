import torch

from falkon.options import FalkonOptions
from falkon.preconditioner.flk_pc import FalkonPreconditioner
from falkon.preconditioner.pc_utils import check_init
from falkon.utils import decide_cuda
from falkon.preconditioner.preconditioner import Preconditioner


class BloksPreconditioner(Preconditioner):
    """BLOKS Preconditioner for Nystrom KRR

    Parameters
    ----------
    penalty : float
        The regularization parameter for KRR. Must be greater than 0.
    kernel : falkon.kernels.kernel.Kernel
        The kernel object. This is used to compute the M*M kernel
        between inducing points. The kernel matrix is then overwritten by
        the preconditioner itself.
    block_size : int
        The size of each block in the Block Jacobi preconditioner
    recompute_blocks : bool
        Whether all the blocks should be initialized once and stored in memory or
        they should be recomputed at each iteration (thus saving memory, but requiring
        more time for the recomputation).
    opt : FalkonOptions
        Additional options to be used in computing the preconditioner.
        Relevant options are:

        - pc_epsilon : the jitter to add to the kernel matrix to make
            it positive-definite and allow Cholesky decomposition.
            This can be either a float, or a dictionary mapping from
            torch datatypes (e.g. float32, float64) to an appropriate
            float. Typically float32 requires more jitter than float64.
        - cpu_preconditioner : a boolean value which overrides CPU/GPU
            settings and forces the function to compute the whole
            preconditioner on the CPU. If set to False, we fall back to
            the usual CPU/GPU settings (i.e. 'use_cpu' option and the
            availability of a GPU).

    """
    def __init__(
        self, penalty: float, kernel, block_size: int, recompute_blocks: bool, opt: FalkonOptions
    ):
        super().__init__()
        self.params = opt
        self._use_cuda = decide_cuda(self.params) and not self.params.cpu_preconditioner

        self.X_nys: torch.Tensor | None = None

        self.block_size = block_size
        self.recompute_blocks = recompute_blocks
        self.penalty = penalty
        self.kernel = kernel
        self.opt = opt

        if recompute_blocks:
            self.base_prec = FalkonPreconditioner(penalty=penalty, kernel=kernel, opt=opt)
        else:
            self.blocks = []

    def check_inputs(self, X: torch.Tensor):
        if X.is_cuda and not self._use_cuda:
            raise RuntimeError("use_cuda is set to False, but data is CUDA tensor. Check your options.")

    def init(self, X: torch.Tensor):
        self.check_inputs(X)
        self.X_nys = X
        if not self.recompute_blocks:
            for i in range(self.num_blocks):
                i_start = i * self.block_size
                i_end = (i + 1) * self.block_size
                block = FalkonPreconditioner(penalty=self.penalty, kernel=self.kernel, opt=self.opt)
                block.init(self.X_nys[i_start:i_end])
                self.blocks.append(block)

    def to(self, device):
        if self.X_nys is not None:
            self.X_nys = self.X_nys.to(device)
        return self

    @property
    def num_blocks(self):
        if self.X_nys is None:
            raise RuntimeError("Cannot query num_blocks before initialization")
        M = self.X_nys.shape[0]
        num_blocks = M // self.block_size
        return num_blocks

    @check_init("X_nys")
    def apply(self, v: torch.Tensor) -> torch.Tensor:
        assert self.X_nys is not None
        num_blocks = self.num_blocks

        out = torch.empty_like(v)
        for i in range(num_blocks):
            i_start = i * self.block_size
            i_end = (i + 1) * self.block_size
            if self.recompute_blocks:
                # TODO: Maybe we'd like an option to send smaller nystrom chunks to GPU.
                self.base_prec.init(self.X_nys[i_start:i_end])
                out[i_start:i_end] = self.base_prec.apply(self.base_prec.apply_t(v[i_start:i_end]))
            else:
                out[i_start:i_end] = self.blocks[i].apply(self.blocks[i].apply_t(v[i_start:i_end]))
        return out

    def apply_t(self, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Bloks preconditioner does not support transpose application")

    def __str__(self):
        return (
            f"BloksPreconditioner(block_size={self.block_size}, "
            f"penalty={self.penalty}, recompute_blocks={self.recompute_blocks}, "
            f"kernel={self.kernel})"
        )
