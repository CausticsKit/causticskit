// What the runtime's CUDA sources define, for its C++ sources. A .cu includes this, CUDA's and
// the library's public headers, never the runtime's host headers: ../device.h brings TBB, whose
// <immintrin.h> CUDA 12.0's nvcc cannot parse under GCC 12 (__builtin_ia32_ldtilecfg in
// amxtileintrin.h).
#pragma once

#include <opencaustics/photon.h>

#include <cstdint>

OC_NAMESPACE_BEGIN
namespace detail {

// cudaGetDeviceCount's result (a cudaError_t). A failed initialization (no device or driver,
// or ASan's protected shadow gap) cannot be consumed: every later CUDA call returns it.
int cuda_device_count(int& n) noexcept;

// An OptixAabb.
struct Box {
    float lo[3], hi[3];
};

// Queues the boxes of n > 0 deposits' balls on `stream` (a cudaStream_t): pos -+ radius, as
// mr-sanders' (path_pool.cpp:682-684), clamped to -+FLT_MAX where it overflows, as an infinite
// radius's does (plan-m3 graft 10: OptiX documents no infinite box). The launch's cudaError_t.
int photon_boxes(PhotonNode const* nodes, uint32_t n, Box* boxes, void* stream) noexcept;

} // namespace detail
OC_NAMESPACE_END
