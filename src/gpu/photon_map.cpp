#include "photon_map.h"

#include <opencaustics/radius.h>

#include <cuda_runtime_api.h>
#include <string>

OC_API_NAMESPACE_BEGIN

using oc::detail::check_cuda;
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
    // A PerQuery map's radii are infinite until its query's (plan-m3 graft 12); an empty map,
    // whatever its last build, has none.
    if (desc_.accel != OC_GPU_ACCEL_NONE && m.count && cpu.policy() == OC_RADIUS_PER_QUERY)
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

// Kern et al. 2023 sec. 3.5's per-iteration build, from deposits of a known count (plan-m3 2.3
// Build): the radius of the policy, then the boxes and the GAS, all on the device.
void OCGpuPhotonMapImpl::build(OCGpuDepositArrays const& a, OCGpuDepositsImpl* store,
                               OCRadiusDesc const& radius) {
    char const* const what = store ? "ocGpuPhotonMapBuildDeposits" : "ocGpuPhotonMapBuild";
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    auto const stream = static_cast<cudaStream_t>(device->gpu->desc.stream);
    try {
        if (n) {
            if (store) {
                store->take(map_.items, map_.records);
            } else {
                map_.items.upload(device, a.nodes, n * sizeof(oc::PhotonNode),
                                  (w + "deposits").c_str());
                map_.records.upload(device, a.records, std::size_t{n} * a.record_bytes,
                                    (w + "records").c_str());
            }
            // One readback finds a refused deposit (plan-m3 2.3).
            oc::detail::DeviceMemory refused;
            refused.allocate(device, sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            check_cuda(cudaMemsetAsync(refused.get(), 0, sizeof(uint32_t), stream),
                       "cudaMemsetAsync");
            float const r = radius.policy == OC_RADIUS_GLOBAL
                                ? oc::radius::global(radius.r0, radius.alpha, radius.pass,
                                                     static_cast<int>(radius.dims))
                                : -1.0f;
            auto* const flag = static_cast<uint32_t*>(refused.get());
            check_cuda(oc::detail::deposit_radii(map_.items.get(), n, r, flag, stream),
                       (w + "radii").c_str());
            uint32_t bad = 0;
            // Into pageable memory, so it has completed on return (as Accel::build's readback).
            check_cuda(cudaMemcpyAsync(&bad, flag, sizeof(bad), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync");
            if (bad)
                throw Failure(OC_ERROR_INVALID_ARGUMENT,
                              w + "a Deposited radius is NaN or negative, or a position is not "
                                  "finite");
            refused.reset();
            map_.build(device, desc_, what, n, oc::detail::photon_boxes);
        }
    } catch (...) {
        map_.reset();
        throw;
    }
    data_.nodes = static_cast<OCPhotonHeader const*>(map_.items.get());
    data_.records = map_.records.get();
    data_.count = n;
    data_.record_bytes = a.record_bytes;
    data_.generation = oc::detail::next_generation();
    data_.handle = map_.accel.handle();
    data_.kd = 0;
}

void OCGpuPhotonMapImpl::clear() noexcept {
    map_.reset();
    data_ = empty();
}

OC_API_NAMESPACE_END
