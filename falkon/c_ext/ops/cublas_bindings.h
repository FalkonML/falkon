#pragma once

#include <ATen/ATen.h>

namespace falkon {
namespace ops {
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
        int64_t ldb);
} // namespace ops
} // namespace falkon
