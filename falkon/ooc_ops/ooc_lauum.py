import torch

from falkon.options import FalkonOptions
from falkon.utils import devices
from falkon.utils.helpers import sizeof_dtype, solve_quad
from falkon.utils.stream_utils import sync_current_stream
from falkon.utils.tensor_helpers import copy_same_stride, is_contig, is_f_contig
from falkon.ooc_ops.ooc_utils import calc_block_sizes3
from falkon.ooc_ops.parallel_lauum import par_lauum_lower

__all__ = ("gpu_lauum",)


def lauum_max_block_size(n: int, columns: int, tiles: int, avail_ram: int) -> int:
    """Largest B with columns * N * B + tiles * B^2 <= avail_ram"""
    return int(solve_quad(a=tiles, b=columns * n, c=-avail_ram))


def gpu_lauum(
    A: torch.Tensor,
    upper: bool,
    overwrite: bool = True,
    write_opposite: bool = False,
    opt: FalkonOptions | None = None,
):
    """
    Parameters
    -----------
    A : torch.Tensor
        N-by-N triangular matrix.
    upper: bool
        Whether the input matrix is upper or lower triangular.
    overwrite : bool
        Whether to overwrite matrix A or to output the result in a new buffer.
    write_opposite : bool
        Independently of the ``overwrite`` parameter, whether to write the result of the
        triangular multiplication on the 'opposite' side of ``A``. For example, if ``upper == True``
        and ``overwrite == False``, then the result will be written on the lower triangular part
        of the input matrix ``A``.
        While independent, this is mostly useful when ``overwrite == False``, since it can
        effectively avoid allocating a new tensor, and at the same time preserve the original data.
    opt: FalkonOptions or None
        Options for the LAUUM operation. The only relevant options are the one connected to
        GPU memory usage.
    Returns
    -------
    out : torch.Tensor
        A (N x N) tensor. This will share the same memory as the input tensor ``A`` if ``overwrite``
        is set to ``True``, otherwise it will be a newly allocated tensor.
    """
    if opt is None:
        opt = FalkonOptions()
    if not overwrite:
        A = copy_same_stride(A, pin_memory=True)
    if not (is_f_contig(A) or is_contig(A)):
        raise NotImplementedError("LAUUM is only implemented for contiguous matrices")

    double_buffer = True

    # TODO: There is a helper function in mmv_ops for this.
    gpu_info = [v for k, v in devices.get_device_info(opt).items() if k >= 0]
    for g in gpu_info:
        g.usable_memory = min((g.free_memory - 300 * 2**20) * 0.95, opt.max_gpu_mem * 0.95)

    # Parallel can only do lower C or F-contiguous arrays
    # By transposing as necessary, it is able to run with every combination of inputs.
    transposed = False
    if upper:
        A = A.T
        transposed = True

    N = A.shape[0]
    dts = sizeof_dtype(A.dtype)
    if A.is_cuda:  # In-core
        sync_current_stream(A.device)
        gpu_info = [g for g in gpu_info if g.Id == A.device.index]
    if len(gpu_info) < 1:
        raise ValueError("Parallel LAUUM can only run when a GPU is available.")

    if A.is_cuda:
        # One column of blocks (column r is read from A) and two blocks.
        # All computations on the device where the data is stored.
        avail_ram = gpu_info[0].actual_free_mem / dts
        max_bs = lauum_max_block_size(n=N, columns=1, tiles=2, avail_ram=avail_ram)
        double_buffer = False
    else:
        # Two columns of blocks (four with double buffering), two blocks, and one more block with write_opposite to
        # reorder tiles stored transposed.
        avail_ram = min([g.actual_free_mem for g in gpu_info]) / dts
        tiles = 3 if write_opposite else 2
        db_max_bs = lauum_max_block_size(N, 4, tiles, avail_ram)
        nodb_max_bs = lauum_max_block_size(N, 2, tiles, avail_ram)
        max_bs = db_max_bs if double_buffer else nodb_max_bs
    if max_bs < 1:
        raise RuntimeError(
            f"Cannot run parallel LAUUM with minimum available memory of {avail_ram * dts / 2**20:.2f}MB"
        )
    # cuBLAS runs the tile products of an F-ordered matrix (TN GEMMs with a very large K) slower than those of a
    # C-ordered one, and smaller blocks narrow the gap. In C order smaller blocks make the host-device copies (rows
    # of one block) slower instead.
    preferred_bs = 5000 if is_f_contig(A) else 7000
    block_sizes = calc_block_sizes3(max_bs, len(gpu_info), N, preferred_block_size=preferred_bs)

    par_lauum_lower(
        A,
        block_sizes,
        devices=[g.Id for g in gpu_info],
        write_opposite=write_opposite,
        double_buffer=double_buffer,
    )

    if transposed:
        A = A.T
    return A
