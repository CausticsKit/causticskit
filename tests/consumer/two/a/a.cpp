#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#include <cstdlib>

OC_NAMESPACE_USE

static_assert(sizeof(&oc_a::ocGetVersion) > 0, "copy a lives in oc_a");

int run_a() {
    oc::Device d(oc::DeviceDesc::defaults());
    OCGpuDeviceDesc gd;
    ocGpuDeviceDescInit(&gd);
    OCDevice const g = ocNewGpuDevice(d.get(), &gd); // each copy's own, on CUDA device 0
    bool const gpu =
        (g != nullptr) == (d.supports("gpu") && !std::getenv("OC_CONSUMER_NO_CUDA_DEVICE"));
    ocReleaseDevice(g);
    return d && d.error() == OC_ERROR_NONE && ocGetVersion() == OC_VERSION && gpu ? 0 : 1;
}
