#include <causticskit/causticskit.hpp>
#include <causticskit/causticskit_gpu.h>

#include <cstdlib>

CSK_NAMESPACE_USE

static_assert(sizeof(&csk_b::cskRuntimeGetVersion) > 0, "copy b lives in csk_b");

int run_b() {
    csk::Device d(csk::DeviceDesc::defaults());
    CSKGpuDeviceDesc gd;
    cskGpuDeviceDescInit(&gd);
    CSKDevice const g = cskNewGpuDevice(d.get(), &gd); // each copy's own, on CUDA device 0
    bool const gpu =
        (g != nullptr) == (d.supports("gpu") && !std::getenv("CSK_CONSUMER_NO_CUDA_DEVICE"));
    cskReleaseDevice(g);
    return d && d.error() == CSK_ERROR_NONE && cskRuntimeGetVersion() == CSK_VERSION && gpu ? 0 : 1;
}
