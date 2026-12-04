#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#include <cstdio>
#include <cstdlib>
#include <string>

OC_NAMESPACE_USE

int main() {
    oc::Device d(oc::DeviceDesc::defaults());
    if (!d || d.error() != OC_ERROR_NONE || ocGetVersion() != OC_VERSION)
        return 1;
    oc::Device copy = d; // ocRetainDevice
    if (copy.supports("no such feature") || copy.stat("memory.bytes") != 0.0)
        return 1;
    oc::DeviceDesc bad;
    bad.view_version = OC_VIEW_VERSION + 1;
    std::string m;
    if (oc::Device(bad) || oc::Device().error(&m) != OC_ERROR_VERSION_MISMATCH)
        return 1;
    // A GPU build's device on CUDA device 0, or its refusal in a run without one
    // (OC_CONSUMER_NO_CUDA_DEVICE, run.cmake); without the GPU runtime, a refusal.
    OCGpuDeviceDesc gd;
    ocGpuDeviceDescInit(&gd);
    OCDevice const g = ocNewGpuDevice(d.get(), &gd);
    bool const gpu = d.supports("gpu");
    OCError const refusal = gpu ? OC_ERROR_INVALID_ARGUMENT : OC_ERROR_UNSUPPORTED;
    if (gpu && !std::getenv("OC_CONSUMER_NO_CUDA_DEVICE") ? !g || !ocDeviceSupports(g, "gpu")
                                                          : g || oc::Device().error() != refusal)
        return 1;
    ocReleaseDevice(g);
    std::printf("OpenCaustics %s%s\n", ocGetVersionString(), gpu ? " with its GPU runtime" : "");
    return 0;
}
