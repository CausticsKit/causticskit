#include "photon_map.h"

OC_API_NAMESPACE_BEGIN

using oc::detail::Failure;

namespace {

OCGpuPhotonMapData empty() {
    OCGpuPhotonMapData d{};
    d.kd = 1;
    for (int a = 0; a < 3; ++a) {
        d.lo[a] = oc::detail::kInfinity;
        d.hi[a] = -oc::detail::kInfinity;
    }
    return d;
}

} // namespace

OCGpuPhotonMapImpl::OCGpuPhotonMapImpl(OCDeviceImpl* d, OCGpuMapDesc const& desc)
    : Object(d), desc_(desc), data_(empty()) {
    // oc::optix's pick and gather (optix_programs.h), as mr-sanders' (path_pool.cpp:689)
    if (desc_.geometry_flags == OC_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

// mr-sanders AoPool::upload_caustics (path_pool.cpp:670-693)
void OCGpuPhotonMapImpl::upload(OCPhotonMapImpl const& cpu) {
    OCPhotonMapData const m = cpu.data();
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    oc::detail::Scope const scope(*device->gpu);
    clear(); // a refusal or failure leaves no generation, so the next upload copies
    // A PerQuery map's radii are infinite until its query's (plan-m3 graft 12).
    if (desc_.accel != OC_GPU_ACCEL_NONE && cpu.policy() == OC_RADIUS_PER_QUERY)
        throw Failure(OC_ERROR_UNSUPPORTED,
                      "ocGpuPhotonMapUpload: a PerQuery map takes OC_GPU_ACCEL_NONE");
    map_.upload(device, desc_, "ocGpuPhotonMapUpload", "deposits", m.nodes, sizeof(oc::PhotonNode),
                m.records, m.record_bytes, m.times, m.count, oc::detail::photon_boxes);
    data_.nodes = static_cast<OCPhotonHeader const*>(map_.items.get());
    data_.records = map_.records.get();
    data_.times = static_cast<OCPhotonTime const*>(map_.times.get());
    data_.count = m.count;
    data_.record_bytes = m.record_bytes;
    data_.generation = m.generation;
    data_.handle = map_.accel.handle();
    cpu.bounds(data_.lo, data_.hi);
}

void OCGpuPhotonMapImpl::clear() noexcept {
    map_.reset();
    data_ = empty();
}

OC_API_NAMESPACE_END
