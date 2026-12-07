#include "beam_map.h"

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

void CSKGpuBeamMapImpl::clear() noexcept {
    map_.reset();
    data_ = {};
}

CSK_API_NAMESPACE_END
