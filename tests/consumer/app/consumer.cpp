#include <causticskit/causticskit_gpu.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>

CSK_NAMESPACE_USE

int main() {
    csk::Device d(csk::DeviceDesc::defaults());
    if (!d || d.error() != CSK_ERROR_NONE || cskRuntimeGetVersion() != CSK_VERSION)
        return 1;
    csk::Device copy = d; // cskRetainDevice
    if (copy.supports("no such feature") || copy.stat("memory.bytes") != 0.0)
        return 1;
    if (d.supports("gpu") != GPU_FOUND || d.supports("beams") != BEAMS_FOUND) // the components
        return 1;
    csk::DeviceDesc bad;
    bad.view_version = CSK_VIEW_VERSION + 1;
    std::string m;
    if (csk::Device(bad) || csk::Device().error(&m) != CSK_ERROR_VERSION_MISMATCH)
        return 1;
    // A GPU build's device on CUDA device 0, or its refusal in a run without one
    // (CSK_CONSUMER_NO_CUDA_DEVICE, run.cmake); without the GPU runtime, a refusal.
    csk::gpu::Device const g(d, csk::gpu::DeviceDesc{});
    bool const gpu = d.supports("gpu");
    CSKError const refusal = gpu ? CSK_ERROR_DEVICE : CSK_ERROR_UNSUPPORTED;
    if (gpu && !std::getenv("CSK_CONSUMER_NO_CUDA_DEVICE") ? !g || !g.supports("gpu")
                                                           : g || csk::Device().error() != refusal)
        return 1;
    std::printf("CausticsKit %s%s\n", CSK_VERSION_STRING, gpu ? " with its GPU runtime" : "");
    return 0;
}
