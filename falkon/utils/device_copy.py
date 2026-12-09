import torch.cuda

from .helpers import sizeof_dtype
from .tensor_helpers import is_contig, is_contig_vec, is_f_contig

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    try:
        from cuda import cudart  # cuda-python < 12.6
    except ImportError:
        cudart = None


def _check(res, fn_name: str):
    err = res[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{fn_name} failed with {err}")


def _get_cudart():
    if cudart is None:
        raise ImportError("CUDA runtime bindings not found. Please install the `cuda-bindings` package.")
    return cudart


def _current_stream_handle() -> int:
    return torch.cuda.current_stream().cuda_stream


def cuda_1d_copy(src_tensor, dest_tensor, count):
    rt = _get_cudart()
    _check(
        rt.cudaMemcpy(dest_tensor.data_ptr(), src_tensor.data_ptr(), count, rt.cudaMemcpyKind.cudaMemcpyDefault),
        "cudaMemcpy",
    )


def cuda_1d_copy_async(src_tensor, dest_tensor, count):
    rt = _get_cudart()
    _check(
        rt.cudaMemcpyAsync(
            dest_tensor.data_ptr(),
            src_tensor.data_ptr(),
            count,
            rt.cudaMemcpyKind.cudaMemcpyDefault,
            _current_stream_handle(),
        ),
        "cudaMemcpyAsync",
    )


def cuda_2d_copy(src_tensor, src_pitch, dest_tensor, dest_pitch, width, height):
    rt = _get_cudart()
    _check(
        rt.cudaMemcpy2D(
            dest_tensor.data_ptr(),
            dest_pitch,
            src_tensor.data_ptr(),
            src_pitch,
            width,
            height,
            rt.cudaMemcpyKind.cudaMemcpyDefault,
        ),
        "cudaMemcpy2D",
    )


def cuda_2d_copy_async(src_tensor, src_pitch, dest_tensor, dest_pitch, width, height):
    rt = _get_cudart()
    _check(
        rt.cudaMemcpy2DAsync(
            dest_tensor.data_ptr(),
            dest_pitch,
            src_tensor.data_ptr(),
            src_pitch,
            width,
            height,
            rt.cudaMemcpyKind.cudaMemcpyDefault,
            _current_stream_handle(),
        ),
        "cudaMemcpy2DAsync",
    )


# The former cuBLAS-based copies (cublas{Set,Get}Matrix[Async]) copy a column-major
# `rows x cols` matrix with leading dimensions `ld_src`, `ld_dest` (in elements).
# This is a 2D memcpy where each column is a "row" of the copy: pitch = ld * elem_size,
# width = rows * elem_size, height = cols.
def _cublas_like_2d_copy(rows, cols, elem_size, src, ld_src, dest, ld_dest, non_blocking):
    fn = cuda_2d_copy_async if non_blocking else cuda_2d_copy
    fn(
        src_tensor=src,
        src_pitch=ld_src * elem_size,
        dest_tensor=dest,
        dest_pitch=ld_dest * elem_size,
        width=rows * elem_size,
        height=cols,
    )


def cublas_2d_copy_to_dev(rows, cols, elem_size, host_tensor, lda, dev_tensor, ldb):
    _cublas_like_2d_copy(rows, cols, elem_size, host_tensor, lda, dev_tensor, ldb, non_blocking=False)


def cublas_2d_copy_to_dev_async(rows, cols, elem_size, host_tensor, lda, dev_tensor, ldb):
    _cublas_like_2d_copy(rows, cols, elem_size, host_tensor, lda, dev_tensor, ldb, non_blocking=True)


def cublas_2d_copy_to_host(rows, cols, elem_size, dev_tensor, lda, host_tensor, ldb):
    _cublas_like_2d_copy(rows, cols, elem_size, dev_tensor, lda, host_tensor, ldb, non_blocking=False)


def cublas_2d_copy_to_host_async(rows, cols, elem_size, dev_tensor, lda, host_tensor, ldb):
    _cublas_like_2d_copy(rows, cols, elem_size, dev_tensor, lda, host_tensor, ldb, non_blocking=True)


def check_copy(origin, dest, check_dtypes=True):
    if check_dtypes:
        # Data-types
        if origin.dtype != dest.dtype:
            raise ValueError(f"Data types of origin and destination ({origin.dtype}, {dest.dtype}) do not match.")
    # Sizes
    if origin.size() != dest.size():
        raise ValueError(f"Size of origin ({origin.size()}) does not match size of destination ({dest.size()})")
    # Contiguity
    if is_f_contig(origin, strict=False):
        if not is_f_contig(dest, strict=False):
            raise ValueError(
                f"origin is F-contig (strides {origin.stride()}), while destination "
                f"is not (strides {dest.stride()})"
            )
    elif is_contig(origin):  # H is C-contiguous
        if not is_contig(dest) or is_f_contig(dest, strict=True):
            raise ValueError(
                f"origin is C-contig (strides {origin.stride()}), while destination "
                f"is not (strides {dest.stride()})"
            )
    else:
        raise ValueError(f"origin is not memory-contiguous (strides {origin.stride()})")


def copy(origin, dest, non_blocking=False, allow_dtype_change=False):
    check_copy(origin, dest, check_dtypes=not allow_dtype_change)

    if origin.device.type == dest.device.type:
        dest.copy_(origin)
    elif origin.device.type == "cpu":  # host -> dev
        copy_to_device(origin.shape[0], origin.shape[1], origin, 0, 0, dest, 0, 0, non_blocking)
    else:  # dev -> host
        copy_to_host(origin.shape[0], origin.shape[1], origin, 0, 0, dest, 0, 0, non_blocking)
    return dest


# noinspection PyProtectedMember
def copy_to_host(rows, cols, D, Di, Dj, H, Hi, Hj, non_blocking=False):
    D_narrow = D.narrow(0, Di, rows).narrow(1, Dj, cols)
    H_narrow = H.narrow(0, Hi, rows).narrow(1, Hj, cols)

    H_narrow_final = None
    if H.dtype != D.dtype:
        # First copy `D_narrow` to a matrix with the same dtype on the host
        # then copy this last matrix to `H_narrow` (at the end of this function).
        H_temp = torch.empty_like(D_narrow, device=H.device)
        H_narrow_final = H_narrow
        H_narrow = H_temp

    dts = sizeof_dtype(D.dtype)

    if is_contig_vec(H_narrow) and is_contig_vec(D_narrow):
        if non_blocking:
            cuda_1d_copy_async(src_tensor=D_narrow, dest_tensor=H_narrow, count=(rows * cols) * dts)
        else:
            cuda_1d_copy(src_tensor=D_narrow, dest_tensor=H_narrow, count=(rows * cols) * dts)
    elif is_f_contig(D, strict=True):
        if non_blocking:
            cublas_2d_copy_to_host_async(rows, cols, dts, D_narrow, D_narrow.stride(1), H_narrow, H_narrow.stride(1))
        else:
            cublas_2d_copy_to_host(rows, cols, dts, D_narrow, D_narrow.stride(1), H_narrow, H_narrow.stride(1))
    elif is_contig(D):
        if non_blocking:
            cuda_2d_copy_async(
                src_tensor=D_narrow,
                src_pitch=D_narrow.stride(0) * dts,
                dest_tensor=H_narrow,
                dest_pitch=H_narrow.stride(0) * dts,
                width=cols * dts,
                height=rows,
            )
        else:
            cuda_2d_copy(
                src_tensor=D_narrow,
                src_pitch=D_narrow.stride(0) * dts,
                dest_tensor=H_narrow,
                dest_pitch=H_narrow.stride(0) * dts,
                width=cols * dts,
                height=rows,
            )
    else:
        raise ValueError(f"Cannot copy from a non-contiguous device matrix (strides {D_narrow.stride()}).")

    if H.dtype != D.dtype:
        assert H_narrow_final is not None
        H_narrow_final.copy_(H_narrow)  # Blocking copy since it's H->H.


# noinspection PyProtectedMember
def copy_to_device(rows, cols, H, Hi, Hj, D, Di, Dj, non_blocking=False):
    H_narrow = H.narrow(0, Hi, rows).narrow(1, Hj, cols)
    D_narrow = D.narrow(0, Di, rows).narrow(1, Dj, cols)

    if H.dtype != D.dtype:
        # First copy `H_narrow` to another matrix with correct dtype also on host
        # then copy this last matrix to `D`.
        H_right_dt = torch.empty_like(H_narrow, dtype=D.dtype)
        H_right_dt.copy_(H)  # Copy here will be blocking since it's H->H
        H_narrow = H_right_dt

    dts = sizeof_dtype(D.dtype)
    if is_contig_vec(H_narrow) and is_contig_vec(D_narrow):
        if non_blocking:
            cuda_1d_copy_async(src_tensor=H_narrow, dest_tensor=D_narrow, count=(rows * cols) * dts)
        else:
            cuda_1d_copy(src_tensor=H_narrow, dest_tensor=D_narrow, count=(rows * cols) * dts)
    elif is_f_contig(H, strict=True):
        if non_blocking:
            cublas_2d_copy_to_dev_async(rows, cols, dts, H_narrow, H_narrow.stride(1), D_narrow, D_narrow.stride(1))
        else:
            cublas_2d_copy_to_dev(rows, cols, dts, H_narrow, H_narrow.stride(1), D_narrow, D_narrow.stride(1))
    elif is_contig(H):
        if non_blocking:
            cuda_2d_copy_async(
                src_tensor=H_narrow,
                src_pitch=H_narrow.stride(0) * dts,
                dest_tensor=D_narrow,
                dest_pitch=D_narrow.stride(0) * dts,
                width=cols * dts,
                height=rows,
            )
        else:
            cuda_2d_copy(
                src_tensor=H_narrow,
                src_pitch=H_narrow.stride(0) * dts,
                dest_tensor=D_narrow,
                dest_pitch=D_narrow.stride(0) * dts,
                width=cols * dts,
                height=rows,
            )
    else:
        raise ValueError(f"Cannot copy from a non-contiguous host matrix (strides {H_narrow.stride()}).")
    return D_narrow
