#pragma once

#include <cublas_v2.h>

namespace falkon {
namespace ops {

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
    int ldb);

} // namespace ops
} // namespace falkon
