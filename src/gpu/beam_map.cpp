#include "beam_map.h"

#include <cuda_runtime_api.h>
#include <string>

CSK_API_NAMESPACE_BEGIN

CSKGpuBeamMapImpl::CSKGpuBeamMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc)
    : Object(d), desc_(desc) {
    // mr-sanders' (path_pool.cpp:919): its beam intersection programs gather and report
    // nothing (plan-m3 2.2)
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
}

// mr-sanders AoPool::upload_beams (path_pool.cpp:903-925)
void CSKGpuBeamMapImpl::upload(CSKBeamMapData const& m) {
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    csk::detail::Scope const scope(*device->gpu);
    clear(); // a failure leaves no generation, so the next upload copies (:923)
    map_.upload(device, desc_, "cskGpuBeamMapUpload", "beams", m.headers, sizeof(csk::beam::Header),
                m.records, m.record_bytes, m.times, m.count, csk::detail::beam_boxes);
    data_ = {static_cast<CSKBeamHeader const*>(map_.items.get()),
             map_.records.get(),
             static_cast<CSKPhotonTime const*>(map_.times.get()),
             m.count,
             m.record_bytes,
             m.generation,
             map_.accel.handle()};
}

// cskBeamMapBuild's untimed build (beam_map.cpp) on the device: the beams copied in their order
// and checked, then the upload's boxes and structure.
void CSKGpuBeamMapImpl::build(CSKGpuBeamArrays const& a, char const* what) {
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    try {
        csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams", n);
        if (n) {
            auto const s = static_cast<cudaStream_t>(device->gpu->desc.stream);
            csk::detail::DeviceMemory refused;
            refused.allocate(device, sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            map_.items.upload(device, a.headers, n * sizeof(csk::beam::Header),
                              (w + "beams").c_str());
            map_.records.upload(device, a.records, std::size_t{n} * a.record_bytes,
                                (w + "records").c_str());
            csk::detail::check_cuda(cudaMemsetAsync(refused.get(), 0, sizeof(uint32_t), s),
                                    "cudaMemsetAsync");
            auto* const flag = static_cast<uint32_t*>(refused.get());
            csk::detail::check_cuda(csk::detail::beam_check(map_.items.get(), n, flag, s),
                                    (w + "the beams' check").c_str());
            uint32_t r = 0;
            csk::detail::read_back(device, &r, flag, sizeof(r));
            if (r)
                throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                           w + "a beam's radius < 0 or NaN, or its ends +- radius "
                                               "past 1.844e18");
            map_.build(device, desc_, what, n, csk::detail::beam_boxes);
        }
    } catch (...) {
        csk::detail::drain(device);
        clear();
        throw;
    }
    data_ = {static_cast<CSKBeamHeader const*>(map_.items.get()),
             map_.records.get(),
             nullptr,
             n,
             a.record_bytes,
             csk::detail::next_generation(),
             map_.accel.handle()};
}

void CSKGpuBeamMapImpl::clear() noexcept {
    map_.reset();
    data_ = {};
}

CSK_API_NAMESPACE_END
