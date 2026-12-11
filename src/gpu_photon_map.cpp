#include "gpu_photon_map.h"

#include <causticskit/radius.h>

#include <climits>
#include <cuda_runtime_api.h>
#include <string>

#include "gpu_pairs.h"
#include "knn.h"
#include "run_passes.h"

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

CSKPhotonMapData empty_data() {
    CSKPhotonMapData d{};
    for (int a = 0; a < 3; ++a) {
        d.lo[a] = kInfinity;
        d.hi[a] = -kInfinity;
    }
    return d;
}

cudaStream_t stream(CSKDeviceImpl* d) {
    return static_cast<cudaStream_t>(d->gpu->desc.stream);
}

// optix::Photon's node offset for records of record_bytes (CSKPhotonMapData).
std::size_t node_offset(uint32_t record_bytes) {
    return (std::size_t{record_bytes} + 3) / 4 * 4;
}

} // namespace

GpuPhotonMap::GpuPhotonMap(CSKDeviceImpl* d, MapDesc const& desc)
    : CSKPhotonMapImpl(d), desc_(desc), data_(empty_data()) {
    // csk::optix's pick and gather need one any-hit call a primitive (optix_programs.h)
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

// Grown only, as gpu_deposits.cpp's scratch, and none for an empty map.
void GpuPhotonMap::reserve(uint32_t n, uint32_t record_bytes, char const* what) {
    pitch_ = node_offset(record_bytes) + sizeof(PhotonNode);
    if (!n)
        photons_.reset();
    else if (n * pitch_ > photons_.bytes())
        photons_.allocate(device, n * pitch_, 16, (std::string(what) + ": photons").c_str());
}

void GpuPhotonMap::interleave(void const* from, std::size_t bytes, std::size_t offset, uint32_t n) {
    if (bytes && n)
        check_cuda(cudaMemcpy2DAsync(static_cast<char*>(photons_.get()) + offset, pitch_, from,
                                     bytes, bytes, n, cudaMemcpyDeviceToDevice, stream(device)),
                   "cudaMemcpy2DAsync");
}

void GpuPhotonMap::build_accel(DeviceMemory nodes, uint32_t n, char const* what) {
    if (!n)
        return;
    static_assert(sizeof(Box) == sizeof(PhotonNode));
    check_cuda(
        photon_boxes(nodes.get(), n, static_cast<Box*>(nodes.get()), device->gpu->desc.stream),
        (std::string(what) + ": boxes").c_str());
    map_.accel.build(device, std::move(nodes), n, desc_);
}

void GpuPhotonMap::upload(CpuPhotonMap const& cpu) {
    CSKPhotonMapData const m = cpu.data();
    Source const s{m.nodes,
                   m.records,
                   m.times,
                   m.count,
                   m.record_bytes,
                   {m.lo[0], m.lo[1], m.lo[2]},
                   {m.hi[0], m.hi[1], m.hi[2]},
                   cpu.policy(),
                   m.generation,
                   true};
    take(s, "cskPhotonMapUpload");
}

// Under an accel the upload interleaves on the device (Q17): the records' staging is freed
// before the nodes' is allocated, the boxes overwrite the latter, and the structure is built
// last, as over arrays.
void GpuPhotonMap::take(Source const& m, char const* what) {
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    Scope const scope(*device->gpu);
    empty(); // a refusal or failure leaves no generation, so the next upload copies
    // A PerQuery map's radii are infinite until its query's (plan-m3 graft 12); an empty map,
    // whatever its last build, has none.
    if (desc_.accel != CSK_GPU_ACCEL_NONE && m.n && m.policy == CSK_RADIUS_PER_QUERY)
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      std::string(what) + ": a PerQuery map takes CSK_GPU_ACCEL_NONE");
    uint32_t const n = m.n;
    if (desc_.accel == CSK_GPU_ACCEL_NONE) {
        map_.upload(device, desc_, what, "deposits", m.nodes, sizeof(PhotonNode), m.records,
                    m.record_bytes, m.times, n, photon_boxes);
    } else {
        GpuMap::check_capacity(*device->gpu, desc_, what, "deposits", n);
        std::string const w = std::string(what) + ": ";
        try {
            reserve(n, m.record_bytes, what);
            {
                DeviceMemory records;
                records.upload(device, m.records, std::size_t{n} * m.record_bytes,
                               (w + "records").c_str());
                interleave(records.get(), m.record_bytes, 0, n);
            }
            map_.times.upload(device, m.times, m.times ? n * sizeof(PhotonTime) : 0,
                              (w + "times").c_str());
            DeviceMemory nodes;
            nodes.upload(device, m.nodes, n * sizeof(PhotonNode), (w + "deposits").c_str());
            interleave(nodes.get(), sizeof(PhotonNode), node_offset(m.record_bytes), n);
            build_accel(std::move(nodes), n, what);
            if (n) // critic G9: only a call that copies waits
                check_cuda(cudaStreamSynchronize(stream(device)), "cudaStreamSynchronize");
        } catch (...) {
            drain(device);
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
    for (int a = 0; a < 3; ++a) {
        data_.lo[a] = m.lo[a];
        data_.hi[a] = m.hi[a];
    }
    policy_ = m.policy;
    kd_ = m.kd;
}

GpuPhotonMap::Layout GpuPhotonMap::layout(char const* what, bool walk) const {
    Layout l;
    uint32_t const n = data_.count, rb = data_.record_bytes;
    l.source = {data_.nodes, data_.records, data_.times,      n,  rb, {},
                {},          policy_,       data_.generation, kd_};
    for (int a = 0; a < 3; ++a) {
        l.source.lo[a] = data_.lo[a];
        l.source.hi[a] = data_.hi[a];
    }
    if (desc_.accel == CSK_GPU_ACCEL_NONE || !n)
        return l;
    std::string const w = std::string(what) + ": ";
    void* const s = device->gpu->desc.stream;
    std::size_t const node_bytes = n * sizeof(PhotonNode);
    try {
        l.nodes.allocate(device, node_bytes, 16, (w + "nodes").c_str());
        l.records.allocate(device, std::size_t{n} * rb, 16, (w + "records").c_str());
        auto const apart = [&](void* to, std::size_t bytes, std::size_t offset) {
            if (bytes)
                check_cuda(
                    cudaMemcpy2DAsync(to, bytes, static_cast<char const*>(photons_.get()) + offset,
                                      pitch_, bytes, n, cudaMemcpyDeviceToDevice, stream(device)),
                    "cudaMemcpy2DAsync");
        };
        apart(l.nodes.get(), sizeof(PhotonNode), node_offset(rb));
        apart(l.records.get(), rb, 0);
        if (walk && !kd_) { // no times: they take Knn
            std::size_t bytes = 0;
            check_cuda(kd_order_bytes(n, bytes), (w + "the kd order").c_str());
            DeviceMemory scratch, ordered, sorted;
            scratch.allocate(device, bytes, 16, (w + "the kd order").c_str());
            ordered.allocate(device, node_bytes, 16, (w + "nodes in kd order").c_str());
            sorted.allocate(device, std::size_t{n} * rb, 16, (w + "records in kd order").c_str());
            KdOrder order;
            check_cuda(kd_order(l.nodes.get(), n, scratch.get(), order, s),
                       (w + "the kd order").c_str());
            check_cuda(kd_nodes(l.nodes.get(), order, n, ordered.get(), s),
                       (w + "nodes in kd order").c_str());
            if (rb)
                check_cuda(kd_rows(l.records.get(), rb, order, n, sorted.get(), rb, s),
                           (w + "records in kd order").c_str());
            uint32_t box[6];
            read_back(device, box, order.box, sizeof(box));
            kd_box(box, l.source.lo, l.source.hi);
            l.nodes = std::move(ordered);
            l.records = std::move(sorted);
            l.source.kd = true;
        }
        if (walk)
            check_cuda(kd_reach(l.nodes.get(), n, s), (w + "reach").c_str());
        check_cuda(cudaStreamSynchronize(stream(device)), "cudaStreamSynchronize");
    } catch (...) {
        drain(device);
        throw;
    }
    l.source.nodes = l.nodes.get();
    l.source.records = l.records.get();
    return l;
}

void GpuPhotonMap::download(CpuPhotonMap& cpu) const {
    if (cpu.data().generation == data_.generation)
        return; // as an upload: no CUDA call
    Scope const scope(*device->gpu);
    try {
        Layout const l = layout("cskPhotonMapDownload", true);
        Source const& m = l.source;
        CpuPhotonMap::Arrays const a = cpu.receive(m.n, m.record_bytes, m.times != nullptr);
        if (m.n) {
            read_back(device, a.nodes, m.nodes, m.n * sizeof(PhotonNode));
            if (m.record_bytes)
                read_back(device, a.records, m.records, std::size_t{m.n} * m.record_bytes);
            if (m.times)
                read_back(device, a.times, m.times, m.n * sizeof(PhotonTime));
        }
        cpu.take(m.lo, m.hi, m.policy, m.generation);
    } catch (...) {
        cpu.clear();
        throw;
    }
}

// The source's layout is made, and freed, in its context; the copy, by unified addressing (CUDA
// Programming Guide §3.4.2.1), on this map's stream.
void GpuPhotonMap::copy_from(CSKPhotonMapImpl const& other) {
    auto const& from = static_cast<GpuPhotonMap const&>(other);
    if (from.data_.generation == data_.generation)
        return;
    Scope const there(*from.device->gpu);
    Layout const l = from.layout("cskPhotonMapCopyFrom", desc_.accel == CSK_GPU_ACCEL_NONE);
    take(l.source, "cskPhotonMapCopyFrom");
}

// Kern et al. 2023 sec. 3.5's per-iteration build, from deposits of a known count (plan-m3 2.3
// Build), all on the device: the radius of the policy; without an accel, or for the Knn radii,
// the kd order (gpu_kd.cu), the time widths and those radii; without an accel the reach, with one
// the interleave, the boxes and the GAS. Each readback waits for what reads the arrays freed
// after it, so that no free waits.
void GpuPhotonMap::make(CSKGpuPhotonArrays const& a, CSKRadiusDesc const& radius,
                        char const* what) {
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    bool const split = desc_.accel == CSK_GPU_ACCEL_NONE;
    bool const knn = radius.policy == CSK_RADIUS_KNN;
    bool const kd = split || knn; // the kd walk's order, which the Knn radii's search takes too
    try {
        if (!split)
            reserve(n, a.record_bytes, what);
        if (n) {
            void* const s = device->gpu->desc.stream;
            std::size_t const node_bytes = n * sizeof(PhotonNode);
            std::size_t const time_bytes = a.times ? n * sizeof(PhotonTime) : 0;
            DeviceMemory nodes, found, scratch, ordered, sorted, times, heaps, flags;
            found.allocate(device, 2 * sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            if (kd) {
                std::size_t bytes = 0;
                check_cuda(kd_order_bytes(n, bytes), (w + "the kd order").c_str());
                scratch.allocate(device, bytes, 16, (w + "the kd order").c_str());
                ordered.allocate(device, node_bytes, 16, (w + "deposits in kd order").c_str());
                if (split)
                    sorted.allocate(device, std::size_t{n} * a.record_bytes, 16,
                                    (w + "records in kd order").c_str());
            }
            if (time_bytes) // Knn's
                times.allocate(device, time_bytes, 16, (w + "times in kd order").c_str());
            // last, so that no copy is queued when an allocation is refused
            nodes.upload(device, a.nodes, node_bytes, (w + "deposits").c_str());
            if (!kd)
                interleave(a.records, a.record_bytes, 0, n);
            // One readback finds a refused deposit and counts the timed (plan-m3 2.3).
            check_cuda(cudaMemsetAsync(found.get(), 0, found.bytes(), stream(device)),
                       "cudaMemsetAsync");
            float const r = radius.policy == CSK_RADIUS_GLOBAL
                                ? csk::radius::global(radius.r0, radius.alpha, radius.pass,
                                                      static_cast<int>(radius.dims))
                            : radius.policy == CSK_RADIUS_DEPOSITED ? -1.0f
                                                                    : kInfinity;
            check_cuda(
                deposit_radii(nodes.get(), n, r, a.times, static_cast<uint32_t*>(found.get()), s),
                (w + "radii").c_str());
            uint32_t seen[2]; // a refused deposit, the timed
            read_back(device, seen, found.get(), sizeof(seen));
            if (seen[0])
                throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                              w + "a Deposited radius is NaN or negative, or a position or a "
                                  "time is not finite");
            found.reset();
            if (kd) {
                KdOrder order;
                check_cuda(kd_order(nodes.get(), n, scratch.get(), order, s),
                           (w + "the kd order").c_str());
                check_cuda(kd_nodes(nodes.get(), order, n, ordered.get(), s),
                           (w + "deposits in kd order").c_str());
                if (a.record_bytes)
                    check_cuda(kd_rows(a.records, a.record_bytes, order, n,
                                       split ? sorted.get() : photons_.get(),
                                       split ? a.record_bytes : pitch_, s),
                               (w + "records in kd order").c_str());
                if (time_bytes)
                    check_cuda(kd_rows(a.times, sizeof(PhotonTime), order, n, times.get(),
                                       sizeof(PhotonTime), s),
                               (w + "times in kd order").c_str());
                uint32_t box[6];
                read_back(device, box, order.box, sizeof(box));
                kd_box(box, data_.lo, data_.hi);
                nodes = std::move(ordered);
                scratch.reset();
                // The time widths' memory, now that no work is queued, or the times as they are.
                uint32_t const kept = radius.knn + 1,
                               N = static_cast<uint32_t>(time_neighbours(radius.knn, seen[1]));
                uint32_t threads = 0;
                if (seen[1]) {
                    std::size_t bytes = 0;
                    check_cuda(time_width_heaps(n, N, kept, threads, bytes),
                               (w + "the time widths").c_str());
                    heaps.allocate(device, bytes, 16, (w + "the time widths' heaps").c_str());
                    flags.allocate(device, n, 1, (w + "the time widths' flags").c_str());
                    map_.times.allocate(device, time_bytes, 16, (w + "times").c_str());
                } else {
                    map_.times = std::move(times);
                }
                // photon_map.cpp's radius stage, in place: the time widths, then the Knn radii
                // where no width set one
                auto* const p = static_cast<PhotonNode*>(nodes.get());
                auto* const set = static_cast<unsigned char*>(flags.get());
                float const cap2 = radius.max_radius * radius.max_radius;
                if (seen[1])
                    check_cuda(time_widths(p, n, times.get(), map_.times.get(), set, N, kept, cap2,
                                           heaps.get(), threads, s),
                               (w + "the time widths").c_str());
                if (knn)
                    check_cuda(knn_radii(p, n, kept, cap2, &p->radius, sizeof(*p), set, s),
                               (w + "the Knn radii").c_str());
                if (split) // the kd walk's alone
                    check_cuda(kd_reach(p, n, s), (w + "reach").c_str());
            }
            if (split) {
                map_.items = std::move(nodes);
                map_.records = std::move(sorted);
            } else {
                interleave(nodes.get(), sizeof(PhotonNode), node_offset(a.record_bytes), n);
                build_accel(std::move(nodes), n, what);
            }
            check_cuda(cudaStreamSynchronize(stream(device)), "cudaStreamSynchronize");
        }
    } catch (...) {
        drain(device);
        clear();
        throw;
    }
    data_.nodes = static_cast<CSKPhotonHeader const*>(map_.items.get());
    data_.records = map_.records.get();
    data_.photons = photons_.get();
    data_.times = static_cast<CSKPhotonTime const*>(map_.times.get());
    data_.count = n;
    data_.record_bytes = a.record_bytes;
    data_.generation = next_generation();
    data_.handle = map_.accel.handle();
    policy_ = radius.policy;
    kd_ = kd;
}

void GpuPhotonMap::check(char const* what, uint32_t n, bool timed, CSKRadiusDesc const& r) const {
    bool const accel = desc_.accel != CSK_GPU_ACCEL_NONE;
    bool const knn = r.policy == CSK_RADIUS_KNN;
    auto const refuse = [&](bool refused, CSKError e, char const* why) {
        if (refused)
            throw Failure(e, std::string(what) + why);
    };
    refuse(timed && !knn, CSK_ERROR_UNSUPPORTED, ": timed deposits take the Knn policy only");
    static_assert(kKnnHeap == 65, "the message names 64");
    refuse(knn && r.knn >= kKnnHeap, CSK_ERROR_UNSUPPORTED,
           ": Knn radii of more than 64 neighbours need the CPU map");
    refuse(accel && n && r.policy == CSK_RADIUS_PER_QUERY, CSK_ERROR_UNSUPPORTED,
           ": a PerQuery map takes CSK_GPU_ACCEL_NONE");
    refuse((!accel || knn) && n > static_cast<uint32_t>(INT_MAX), CSK_ERROR_CAPACITY,
           ": more deposits than the kd order's sort counts (INT_MAX)");
    GpuMap::check_capacity(*device->gpu, desc_, what, "deposits", n);
}

void GpuPhotonMap::build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* r) {
    char const* const what = "cskPhotonMapBuild";
    Scope const s(*device->gpu);
    empty();
    check_build(*this, store, r, what);
    auto& g = static_cast<GpuPhotonDeposits&>(*store);
    CSKGpuPhotonArrays const a = g.arrays(); // a failed store's failure
    check(what, a.count, g.desc().timed, *r);
    make(a, *r, what);
    g.empty();
}

void GpuPhotonMap::build_arrays(CSKGpuPhotonArrays const* a, CSKRadiusDesc const* r) {
    char const* const what = "cskPhotonMapBuildArrays";
    Scope const s(*device->gpu);
    empty();
    if (!a || a->size < sizeof(CSKGpuPhotonArrays))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "CSKGpuPhotonArrays: size too small");
    if (a->count && !(a->nodes && (a->records || !a->record_bytes)))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskPhotonMapBuildArrays: null arrays");
    check_radius(r);
    check(what, a->count, a->times != nullptr, *r);
    make(*a, *r, what);
}

void GpuPhotonMap::run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* r, uint64_t count,
                       CSKRangeFunction trace, CSKRangeFunction use, void* user) {
    char const* const what = "cskPhotonMapRunPasses";
    Scope const s(*device->gpu);
    empty();
    check_build(*this, store, r, what);
    if (!trace || !use)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskPhotonMapRunPasses: null function");
    auto& g = static_cast<GpuPhotonDeposits&>(*store);
    check(what, count != 0, g.desc().timed, *r); // as a build of any photons
    // After the host's functions, a Scope again (the store's Clear's own): the context they may
    // have changed, and a CUDA error of theirs left to them.
    run_passes(
        *device, g.run_photons, g.retrying, r->policy != CSK_RADIUS_KNN, count, [&] { empty(); },
        [&](uint64_t a, uint64_t b) {
            g.clear();
            trace(user, a, b);
        },
        [&] {
            Scope const back(*device->gpu);
            CSKGpuPhotonArrays const a = g.arrays(); // a failed store's failure
            check(what, a.count, g.desc().timed, *r);
            make(a, *r, what);
            g.empty();
        },
        [&](uint64_t a, uint64_t b) { use(user, a, b); });
}

void GpuPhotonMap::find_pairs(CSKGpuQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                              void* user) const {
    Scope const s(*device->gpu);
    p.find(*this, q, use, user);
}

void GpuPhotonMap::empty() noexcept {
    map_.reset();
    data_ = empty_data();
}

void GpuPhotonMap::clear() noexcept {
    empty();
    photons_.reset();
}

} // namespace detail
CSK_NAMESPACE_END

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
        check_cuda(knn_radii(on_device.get(), n, knn + 1, cap2, static_cast<float*>(out.get()),
                             sizeof(float), nullptr, stream),
                   "photon map: the Knn radii's launch");
        read_back(gpu, radii, out.get(), n * sizeof(float));
    } catch (...) {
        drain(gpu);
        throw;
    }
}

} // namespace detail
CSK_NAMESPACE_END
