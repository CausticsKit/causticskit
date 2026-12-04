#include "photon_map.h"

#include <cuda_runtime_api.h>
#include <string>

OC_API_NAMESPACE_BEGIN

using oc::detail::check_cuda;
using oc::detail::DeviceMemory;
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

// mr-sanders AoPool::upload_caustics (path_pool.cpp:670-693), its interleave left out (the
// device reads the library's arrays) and its boxes made on the device.
void OCGpuPhotonMapImpl::upload(OCPhotonMapImpl const& cpu) {
    OCPhotonMapData const m = cpu.data();
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    oc::detail::Gpu const& g = *device->gpu;
    oc::detail::Scope const scope(g);
    clear();
    try {
        bool const accel = desc_.accel != OC_GPU_ACCEL_NONE;
        // A PerQuery map's radii are infinite until its query's (plan-m3 graft 12).
        if (accel && cpu.policy() == OC_RADIUS_PER_QUERY)
            throw Failure(OC_ERROR_UNSUPPORTED,
                          "ocGpuPhotonMapUpload: a PerQuery map takes OC_GPU_ACCEL_NONE");
        if (accel && m.count > g.max_primitives_per_gas)
            throw Failure(OC_ERROR_CAPACITY, "ocGpuPhotonMapUpload: " + std::to_string(m.count) +
                                                 " deposits, more than OptiX's GAS holds (" +
                                                 std::to_string(g.max_primitives_per_gas) + ")");
        auto const stream = static_cast<cudaStream_t>(g.desc.stream);
        std::size_t const n = m.count;
        auto const copy = [&](DeviceMemory& to, void const* from, std::size_t bytes,
                              char const* what) {
            if (!bytes)
                return;
            to.allocate(device, bytes, 16, what); // max_align_t's, a record's most (is_record)
            check_cuda(cudaMemcpyAsync(to.get(), from, bytes, cudaMemcpyHostToDevice, stream),
                       "cudaMemcpyAsync");
        };
        copy(nodes_, m.nodes, n * sizeof(oc::PhotonNode), "GPU photon map: nodes");
        copy(records_, m.records, n * m.record_bytes, "GPU photon map: records");
        copy(times_, m.times, m.times ? n * sizeof(oc::PhotonTime) : 0, "GPU photon map: times");
        if (accel && n) {
            DeviceMemory boxes;
            boxes.allocate(device, n * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT,
                           "GPU photon map: boxes");
            static_assert(sizeof(oc::detail::Box) == sizeof(OptixAabb));
            check_cuda(oc::detail::photon_boxes(static_cast<oc::PhotonNode const*>(nodes_.get()),
                                                m.count, static_cast<oc::detail::Box*>(boxes.get()),
                                                g.desc.stream),
                       "photon_boxes");
            accel_.build(device, std::move(boxes), m.count, desc_);
        }
        if (n) // critic G9: only a call that copies waits
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    } catch (...) {
        clear();
        throw;
    }
    data_.nodes = static_cast<OCPhotonHeader const*>(nodes_.get());
    data_.records = records_.get();
    data_.times = static_cast<OCPhotonTime const*>(times_.get());
    data_.count = m.count;
    data_.record_bytes = m.record_bytes;
    data_.generation = m.generation;
    data_.handle = accel_.handle();
    cpu.bounds(data_.lo, data_.hi);
}

void OCGpuPhotonMapImpl::clear() noexcept {
    accel_.reset();
    nodes_.reset();
    records_.reset();
    times_.reset();
    data_ = empty();
}

OC_API_NAMESPACE_END
