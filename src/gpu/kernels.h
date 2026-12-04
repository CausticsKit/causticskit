// What the runtime's CUDA sources define, for its C++ sources. A .cu includes this, CUDA's and
// the library's public headers, never the runtime's host headers: ../device.h brings TBB, whose
// <immintrin.h> CUDA 12.0's nvcc cannot parse under GCC 12 (__builtin_ia32_ldtilecfg in
// amxtileintrin.h).
#pragma once

#include <opencaustics/common.h>

OC_NAMESPACE_BEGIN
namespace detail {

// cudaGetDeviceCount's result (a cudaError_t), in device.cu: the runtime's one CUDA object until
// its kernels (GL5), so that the packaging tests link one in each packaging. A failed
// initialization (no device or driver, or ASan's protected shadow gap) cannot be consumed: every
// later CUDA call returns it.
int cuda_device_count(int& n) noexcept;

} // namespace detail
OC_NAMESPACE_END
