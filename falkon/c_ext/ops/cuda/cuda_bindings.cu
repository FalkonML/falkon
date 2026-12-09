#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include "../helpers.h"

namespace falkon {
namespace ops {

namespace {

std::tuple<int64_t, int64_t> mem_get_info(int64_t device_id) {
    const at::cuda::CUDAGuard device_guard(device_id);
    size_t free;
    size_t total;
    C10_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return std::tuple<int64_t, int64_t>{
        (int64_t)free,
        (int64_t)total
    };
}

} // namespace

// registered as catch-all function since it has no tensor inputs, and dispatcher doesn't know what to do
TORCH_LIBRARY_FRAGMENT(falkon, m) {
    m.def("falkon::mem_get_info", &mem_get_info);
}


} // ops
} // falkon
