#include "beam_map.h"

OC_API_NAMESPACE_BEGIN

OCGpuBeamMapImpl::OCGpuBeamMapImpl(OCDeviceImpl* d, OCGpuMapDesc const& desc)
    : Object(d), desc_(desc) {
    // mr-sanders' (path_pool.cpp:919): its beam intersection programs gather and report
    // nothing (plan-m3 2.2)
    if (desc_.geometry_flags == OC_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
}

// mr-sanders AoPool::upload_beams (path_pool.cpp:903-925)
void OCGpuBeamMapImpl::upload(OCBeamMapData const& m) {
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    oc::detail::Scope const scope(*device->gpu);
    clear(); // a failure leaves no generation, so the next upload copies (:923)
    map_.upload(device, desc_, "ocGpuBeamMapUpload", "beams", m.headers, sizeof(oc::beam::Header),
                m.records, m.record_bytes, m.times, m.count, oc::detail::beam_boxes);
    data_ = {static_cast<OCBeamHeader const*>(map_.items.get()),
             map_.records.get(),
             static_cast<OCPhotonTime const*>(map_.times.get()),
             m.count,
             m.record_bytes,
             m.generation,
             map_.accel.handle()};
}

void OCGpuBeamMapImpl::clear() noexcept {
    map_.reset();
    data_ = {};
}

OC_API_NAMESPACE_END
