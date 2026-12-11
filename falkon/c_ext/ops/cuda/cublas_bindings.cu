#include "cublas_bindings.h"
#include "../helpers.h"
#include "cuda_helpers.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace falkon {
namespace ops {


/*
 * TRSM
 */
template<typename scalar_t>
void trsm(
        cublasHandle_t cublas_handle,
        cublasSideMode_t side,
        cublasFillMode_t uplo,
        cublasOperation_t trans,
        cublasDiagType_t diag,
        int m,
        int n,
        const scalar_t *alpha,
        const scalar_t *A,
        int lda,
        scalar_t *B,
        int ldb) {
    throw std::invalid_argument("scalar_t");
}
template<>
void trsm<double>(
        cublasHandle_t cublas_handle,
        cublasSideMode_t side,
        cublasFillMode_t uplo,
        cublasOperation_t trans,
        cublasDiagType_t diag,
        int m,
        int n,
        const double *alpha,
        const double *A,
        int lda,
        double *B,
        int ldb) {
    FLK_CUDABLAS_CHECK(cublasDtrsm(cublas_handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb));
}
template<>
void trsm<float>(
        cublasHandle_t cublas_handle,
        cublasSideMode_t side,
        cublasFillMode_t uplo,
        cublasOperation_t trans,
        cublasDiagType_t diag,
        int m,
        int n,
        const float *alpha,
        const float *A,
        int lda,
        float *B,
        int ldb) {
    FLK_CUDABLAS_CHECK(cublasStrsm(cublas_handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb));
}



namespace {


/*
 * Torch wrappers for linalg functions
 */

void cublas_trsm(
        const at::Tensor& A,
        at::Tensor& B,
        const at::Scalar& alpha,
        bool left,
        bool upper,
        bool transpose,
        bool unitriangular,
        int64_t m,
        int64_t n,
        int64_t lda,
        int64_t ldb) {
    cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    cublasDiagType_t diag = unitriangular ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
    cublasOperation_t trans = transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasSideMode_t side = left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT;

    AT_DISPATCH_FLOATING_TYPES(A.scalar_type(), "cublas_trsm", [&]{
        auto handle = at::cuda::getCurrentCUDABlasHandle();
        auto A_data = A.data_ptr<scalar_t>();
        auto B_data = B.data_ptr<scalar_t>();
        scalar_t cast_alpha = alpha.to<scalar_t>();
        trsm<scalar_t>(handle, side, uplo, trans, diag, m, n, &cast_alpha, A_data, lda, B_data, ldb);
    });
}


} // namespace

TORCH_LIBRARY_IMPL(falkon, CUDA, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("falkon::cublas_trsm"),
      TORCH_FN(cublas_trsm)
  );
}

} // namespace ops
} // namespace falkon
