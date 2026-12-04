// The GPU runtime's CUDA calls (device.cu), declared without CUDA's headers.
#pragma once

#include <opencaustics/common.h>

OC_NAMESPACE_BEGIN
namespace detail {

// The CUDA devices this process sees; 0 when CUDA fails. A failed initialization (no device or
// driver, or ASan's protected shadow gap) cannot be consumed: every later CUDA call returns it.
int cuda_device_count() noexcept;

} // namespace detail
OC_NAMESPACE_END
