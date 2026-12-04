#include <cuda_runtime_api.h>

#include "kernels.h"

OC_NAMESPACE_BEGIN
namespace detail {

int cuda_device_count(int& n) noexcept {
    return cudaGetDeviceCount(&n);
}

} // namespace detail
OC_NAMESPACE_END
