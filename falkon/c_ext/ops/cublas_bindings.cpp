#include "cublas_bindings.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <torch/types.h>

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
        int64_t ldb) {
    static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("falkon::cublas_trsm", "")
                       .typed<decltype(cublas_trsm)>();
    at::AutoDispatchBelowAutograd guard;
    at::tracer::impl::NoTracerDispatchMode tracer_guard;
    return op.call(
        A,
        B,
        alpha,
        left,
        upper,
        transpose,
        unitriangular,
        m,
        n,
        lda,
        ldb
    );
}

TORCH_LIBRARY_FRAGMENT(falkon, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "falkon::cublas_trsm(Tensor A, Tensor (a!) B, Scalar alpha, bool left, bool upper, bool transpose, bool unitriangular, int m, int n, int lda, int ldb) -> ()"));
}

} // namespace ops
} // namespace falkon
