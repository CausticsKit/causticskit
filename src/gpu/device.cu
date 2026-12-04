#include <cuda_runtime_api.h>

#include "device.h"

OC_NAMESPACE_BEGIN
namespace detail {

int cuda_device_count() noexcept {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess)
        return n;
    (void)cudaGetLastError(); // consumed as mr-sanders' (path.cu:367), where CUDA lets it
    return 0;
}

} // namespace detail
OC_NAMESPACE_END
