#include "photon_map.h"

#include <causticskit/radius.h>

#include <cuda_runtime_api.h>
#include <string>

CSK_API_NAMESPACE_BEGIN

using csk::detail::check_cuda;
using csk::detail::DeviceMemory;
using csk::detail::Failure;

namespace {

CSKGpuPhotonMapData empty_data() {
    CSKGpuPhotonMapData d{};
    d.kd = 1;
    for (int a = 0; a < 3; ++a) {
        d.lo[a] = csk::detail::kInfinity;
        d.hi[a] = -csk::detail::kInfinity;
    }
    return d;
}

cudaStream_t stream(CSKDeviceImpl* d) {
    return static_cast<cudaStream_t>(d->gpu->desc.stream);
}

// optix::Photon's node offset for records of record_bytes (CSKGpuPhotonMapData).
std::size_t node_offset(uint32_t record_bytes) {
    return (std::size_t{record_bytes} + 3) / 4 * 4;
}

} // namespace

CSKGpuPhotonMapImpl::CSKGpuPhotonMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc)
    : Object(d), desc_(desc), data_(empty_data()) {
    // csk::optix's pick and gather (optix_programs.h), as mr-sanders' (path_pool.cpp:689)
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

// Grown only, as deposits.cpp's scratch, and none for an empty map.
void CSKGpuPhotonMapImpl::reserve(uint32_t n, uint32_t record_bytes, char const* what) {
    pitch_ = node_offset(record_bytes) + sizeof(csk::PhotonNode);
    if (!n)
        photons_.reset();
    else if (n * pitch_ > photons_.bytes())
        photons_.allocate(device, n * pitch_, 16, (std::string(what) + ": photons").c_str());
}

void CSKGpuPhotonMapImpl::interleave(void const* from, std::size_t bytes, std::size_t offset,
                                     uint32_t n) {
    if (bytes && n)
        check_cuda(cudaMemcpy2DAsync(static_cast<char*>(photons_.get()) + offset, pitch_, from,
                                     bytes, bytes, n, cudaMemcpyDeviceToDevice, stream(device)),
                   "cudaMemcpy2DAsync");
}

void CSKGpuPhotonMapImpl::build_accel(DeviceMemory nodes, uint32_t n, char const* what) {
    if (!n)
        return;
    static_assert(sizeof(csk::detail::Box) == sizeof(csk::PhotonNode));
    check_cuda(csk::detail::photon_boxes(nodes.get(), n,
                                         static_cast<csk::detail::Box*>(nodes.get()),
                                         device->gpu->desc.stream),
               (std::string(what) + ": boxes").c_str());
    map_.accel.build(device, std::move(nodes), n, desc_);
}

// mr-sanders AoPool::upload_caustics (path_pool.cpp:670-693). Under an accel it interleaves on
// the device, as that did on the host: the records' staging is freed before the nodes' is
// allocated, the boxes overwrite the latter, and the structure is built last, as over arrays.
void CSKGpuPhotonMapImpl::upload(CSKPhotonMapImpl const& cpu) {
    CSKPhotonMapData const m = cpu.data();
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    csk::detail::Scope const scope(*device->gpu);
    empty(); // a refusal or failure leaves no generation, so the next upload copies
    // A PerQuery map's radii are infinite until its query's (plan-m3 graft 12); an empty map,
    // whatever its last build, has none.
    if (desc_.accel != CSK_GPU_ACCEL_NONE && m.count && cpu.policy() == CSK_RADIUS_PER_QUERY)
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      "cskGpuPhotonMapUpload: a PerQuery map takes CSK_GPU_ACCEL_NONE");
    char const* const what = "cskGpuPhotonMapUpload";
    uint32_t const n = m.count;
    if (desc_.accel == CSK_GPU_ACCEL_NONE) {
        map_.upload(device, desc_, what, "deposits", m.nodes, sizeof(csk::PhotonNode), m.records,
                    m.record_bytes, m.times, n, csk::detail::photon_boxes);
    } else {
        csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "deposits", n);
        std::string const w = std::string(what) + ": ";
        try {
            reserve(n, m.record_bytes, what);
            {
                DeviceMemory records;
                records.upload(device, m.records, std::size_t{n} * m.record_bytes,
                               (w + "records").c_str());
                interleave(records.get(), m.record_bytes, 0, n);
            }
            map_.times.upload(device, m.times, m.times ? n * sizeof(csk::PhotonTime) : 0,
                              (w + "times").c_str());
            DeviceMemory nodes;
            nodes.upload(device, m.nodes, n * sizeof(csk::PhotonNode), (w + "deposits").c_str());
            interleave(nodes.get(), sizeof(csk::PhotonNode), node_offset(m.record_bytes), n);
            build_accel(std::move(nodes), n, what);
            if (n) // critic G9: only a call that copies waits
                check_cuda(cudaStreamSynchronize(stream(device)), "cudaStreamSynchronize");
        } catch (...) {
            clear();
            throw;
        }
    }
    data_.nodes = static_cast<CSKPhotonHeader const*>(map_.items.get());
    data_.records = map_.records.get();
    data_.photons = photons_.get();
    data_.times = static_cast<CSKPhotonTime const*>(map_.times.get());
    data_.count = n;
    data_.record_bytes = m.record_bytes;
    data_.generation = m.generation;
    data_.handle = map_.accel.handle();
    cpu.bounds(data_.lo, data_.hi);
}

// Kern et al. 2023 sec. 3.5's per-iteration build, from deposits of a known count (plan-m3 2.3
// Build): the radius of the policy, then under an accel the interleave, the boxes and the GAS,
// all on the device. The records are interleaved before the radii's readback, which waits for
// both, so a store's are freed with no wait of their own.
void CSKGpuPhotonMapImpl::build(CSKGpuDepositArrays const& a, CSKGpuDepositsImpl* store,
                                CSKRadiusDesc const& radius) {
    char const* const what = store ? "cskGpuPhotonMapBuildDeposits" : "cskGpuPhotonMapBuild";
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    bool const split = desc_.accel == CSK_GPU_ACCEL_NONE;
    try {
        if (!split)
            reserve(n, a.record_bytes, what); // first, so that its refusal leaves the store
        if (n) {
            DeviceMemory nodes, records;
            if (store) {
                store->take(nodes, records);
            } else {
                nodes.upload(device, a.nodes, n * sizeof(csk::PhotonNode),
                             (w + "deposits").c_str());
                if (split)
                    records.upload(device, a.records, std::size_t{n} * a.record_bytes,
                                   (w + "records").c_str());
            }
            if (!split)
                interleave(store ? records.get() : a.records, a.record_bytes, 0, n);
            // One readback finds a refused deposit (plan-m3 2.3).
            DeviceMemory refused;
            refused.allocate(device, sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            check_cuda(cudaMemsetAsync(refused.get(), 0, sizeof(uint32_t), stream(device)),
                       "cudaMemsetAsync");
            float const r = radius.policy == CSK_RADIUS_GLOBAL
                                ? csk::radius::global(radius.r0, radius.alpha, radius.pass,
                                                      static_cast<int>(radius.dims))
                                : -1.0f;
            auto* const flag = static_cast<uint32_t*>(refused.get());
            check_cuda(csk::detail::deposit_radii(nodes.get(), n, r, flag, stream(device)),
                       (w + "radii").c_str());
            uint32_t bad = 0;
            // Into pageable memory, so it has completed on return (as Accel::build's readback).
            check_cuda(
                cudaMemcpyAsync(&bad, flag, sizeof(bad), cudaMemcpyDeviceToHost, stream(device)),
                "cudaMemcpyAsync");
            if (bad)
                throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                              w + "a Deposited radius is NaN or negative, or a position is not "
                                  "finite");
            refused.reset();
            if (split) {
                map_.items = std::move(nodes);
                map_.records = std::move(records);
            } else {
                records.reset();
                interleave(nodes.get(), sizeof(csk::PhotonNode), node_offset(a.record_bytes), n);
                build_accel(std::move(nodes), n, what);
            }
            check_cuda(cudaStreamSynchronize(stream(device)), "cudaStreamSynchronize");
        }
    } catch (...) {
        clear();
        throw;
    }
    data_.nodes = static_cast<CSKPhotonHeader const*>(map_.items.get());
    data_.records = map_.records.get();
    data_.photons = photons_.get();
    data_.count = n;
    data_.record_bytes = a.record_bytes;
    data_.generation = csk::detail::next_generation();
    data_.handle = map_.accel.handle();
    data_.kd = 0;
}

void CSKGpuPhotonMapImpl::empty() noexcept {
    map_.reset();
    data_ = empty_data();
}

void CSKGpuPhotonMapImpl::clear() noexcept {
    empty();
    photons_.reset();
}

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

void gpu_knn_radii(CSKDeviceImpl* gpu, PhotonNode const* nodes, uint32_t n, uint32_t knn,
                   float cap2, float* radii) {
    Scope const scope(*gpu->gpu);
    auto* const stream = static_cast<cudaStream_t>(gpu->gpu->desc.stream);
    std::size_t const bytes = std::size_t{n} * sizeof(PhotonNode);
    // Both allocated before either is written: a refusal frees nothing a queued copy writes.
    DeviceMemory on_device, out;
    on_device.allocate(gpu, bytes, 16, "photon map: the Knn radii's nodes");
    out.allocate(gpu, n * sizeof(float), alignof(float), "photon map: the Knn radii");
    try {
        check_cuda(cudaMemcpyAsync(on_device.get(), nodes, bytes, cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync");
        check_cuda(
            knn_radii(on_device.get(), n, knn + 1, cap2, static_cast<float*>(out.get()), stream),
            "photon map: the Knn radii's launch");
        check_cuda(
            cudaMemcpyAsync(radii, out.get(), n * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync");
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    } catch (...) {
        // A queued copy may read `nodes` or write `radii`, the caller's, until the stream has
        // run it (CUDA's API synchronization behavior).
        (void)cudaStreamSynchronize(stream);
        (void)cudaGetLastError();
        throw;
    }
}

} // namespace detail
CSK_NAMESPACE_END
