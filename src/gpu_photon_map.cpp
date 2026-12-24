#include "gpu_photon_map.h"

#include <causticskit/radius.h>

#include <algorithm>
#include <cstring>
#include <cuda_runtime_api.h>
#include <optional>
#include <string>

#include "gpu_pairs.h"
#include "gpu_tree.h"
#include "knn.h"
#include "run_passes.h"
#include "tree.h"

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

CSKPhotonMapData empty_data() {
    CSKPhotonMapData d{};
    PhotonBox const root;
    std::memcpy(&d.root, &root, sizeof(root));
    return d;
}

// The offset of the header in an optix::Photon with records of record_bytes (CSKPhotonMapData).
std::size_t header_offset(uint32_t record_bytes) {
    return (std::size_t{record_bytes} + 3) / 4 * 4;
}

// The radius stage of photon_map.cpp over the photons of a tree, whose radii are infinite on
// entry: the time widths (if `timed` > 0), then the Knn radii where no width set a radius.
void find_radii(CSKDeviceImpl* d, GpuTree& tree, PhotonBall* balls, uint32_t n, PhotonTime* times,
                uint32_t timed, CSKRadiusDesc const& radius, std::string const& w) {
    void* const s = d->gpu->desc.stream;
    PhotonMapView<unsigned char> m;
    m.balls = balls;
    m.nodes = static_cast<PhotonNode const*>(tree.nodes.get());
    m.n = n;
    uint32_t const kept = radius.knn + 1;
    float const cap2 = radius.max_radius * radius.max_radius;
    if (timed) {
        std::string const what = w + "the time widths";
        DeviceMemory radii;
        radii.allocate(d, n * sizeof(float), 16, what.c_str());
        check_cuda(time_radii(times, n, balls, s), what.c_str());
        tree.climb(balls);
        check_cuda(time_widths(m, tree.order.root,
                               static_cast<uint32_t>(time_neighbours(radius.knn, timed)), kept,
                               cap2, balls, times, static_cast<float*>(radii.get()), s),
                   what.c_str());
    }
    tree.climb(balls);
    check_cuda(knn_radii(m, tree.order.root, kept, cap2, balls, s), (w + "the Knn radii").c_str());
}

} // namespace

GpuPhotonMap::GpuPhotonMap(CSKDeviceImpl* d, CSKPhotonMapDesc const& desc)
    : CSKPhotonMapImpl(d), desc_{desc.gpu, desc.build_quality}, data_(empty_data()) {
    // The pick and gather of csk::optix need one any-hit call per primitive (optix_programs.h).
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

// photons_ only grows, and is freed for an empty map.
void GpuPhotonMap::reserve(uint32_t n, uint32_t record_bytes, char const* what) {
    pitch_ = header_offset(record_bytes) + sizeof(PhotonHeader);
    if (!n)
        photons_.reset();
    else if (n * pitch_ > photons_.bytes())
        photons_.allocate(device, n * pitch_, 16, (std::string(what) + ": photons").c_str());
}

void GpuPhotonMap::interleave(void const* from, std::size_t bytes, std::size_t offset, uint32_t n) {
    if (bytes && n)
        check_cuda(cudaMemcpy2DAsync(static_cast<char*>(photons_.get()) + offset, pitch_, from,
                                     bytes, bytes, n, cudaMemcpyDeviceToDevice,
                                     stream(*device->gpu)),
                   "cudaMemcpy2DAsync");
}

void GpuPhotonMap::apart(void* to, std::size_t bytes, std::size_t offset, uint32_t n) const {
    if (bytes && n)
        check_cuda(cudaMemcpy2DAsync(to, bytes, static_cast<char const*>(photons_.get()) + offset,
                                     pitch_, bytes, n, cudaMemcpyDeviceToDevice,
                                     stream(*device->gpu)),
                   "cudaMemcpy2DAsync");
}

void GpuPhotonMap::place(DeviceMemory headers, uint32_t n, CSKRadiusPolicy policy,
                         char const* what) {
    interleave(headers.get(), sizeof(PhotonHeader), pitch_ - sizeof(PhotonHeader), n);
    if (!n || policy == CSK_RADIUS_PER_QUERY)
        return;
    static_assert(sizeof(Box) == sizeof(PhotonHeader));
    check_cuda(
        photon_boxes(headers.get(), n, static_cast<Box*>(headers.get()), device->gpu->desc.stream),
        (std::string(what) + ": boxes").c_str());
    map_.accel.build(device, std::move(headers), n, desc_);
}

void GpuPhotonMap::set(CSKPhotonMapData m) {
    if (desc_.accel != CSK_GPU_ACCEL_NONE) {
        m.node_count = 0;
        m.root = empty_data().root;
    }
    m.balls = static_cast<CSKPhotonBall const*>(map_.items.get());
    m.records = map_.records.get();
    m.host_bits = static_cast<uint16_t const*>(host_bits_.get());
    m.nodes = static_cast<CSKPhotonNode const*>(nodes_.get());
    m.photons = photons_.get();
    m.times = static_cast<CSKPhotonTime const*>(map_.times.get());
    m.handle = map_.accel.handle();
    data_ = m;
}

// With an accel, the photons are copied whole from another map with an accel, or interleaved on
// the device from separate arrays. The structure (none for PerQuery) is built last.
void GpuPhotonMap::take(CSKPhotonMapData const& m, char const* what) {
    if (m.generation == data_.generation)
        return; // no CUDA call
    Scope const scope(*device->gpu);
    empty(); // a refusal or failure leaves no generation, so the next upload copies
    uint32_t const n = m.count;
    std::string const w = std::string(what) + ": ";
    std::size_t const bits_bytes = n * sizeof(uint16_t);
    try {
        if (desc_.accel == CSK_GPU_ACCEL_NONE) {
            nodes_.upload(device, m.nodes, m.node_count * sizeof(PhotonNode),
                          (w + "nodes").c_str());
            host_bits_.upload(device, m.host_bits, bits_bytes, (w + "host bits").c_str());
            map_.upload(device, desc_, what, "deposits", m.balls, sizeof(PhotonBall), m.records,
                        m.record_bytes, m.times, n, nullptr);
        } else {
            GpuMap::check_capacity(*device->gpu, desc_, what, "deposits", n);
            reserve(n, m.record_bytes, what);
            map_.times.upload(device, m.times, m.times ? n * sizeof(PhotonTime) : 0,
                              (w + "times").c_str());
            DeviceMemory headers;
            headers.allocate(device, n * sizeof(PhotonHeader), 16, (w + "deposits").c_str());
            if (m.photons) {
                check_cuda(cudaMemcpyAsync(photons_.get(), m.photons, n * pitch_, cudaMemcpyDefault,
                                           stream(*device->gpu)),
                           "cudaMemcpyAsync");
                apart(headers.get(), sizeof(PhotonHeader), pitch_ - sizeof(PhotonHeader), n);
            } else if (n) {
                { // freed before the balls and host bits are allocated
                    DeviceMemory records;
                    records.upload(device, m.records, std::size_t{n} * m.record_bytes,
                                   (w + "records").c_str());
                    interleave(records.get(), m.record_bytes, 0, n);
                }
                DeviceMemory balls, bits;
                balls.upload(device, m.balls, n * sizeof(PhotonBall), (w + "photons").c_str());
                bits.upload(device, m.host_bits, bits_bytes, (w + "host bits").c_str());
                check_cuda(photon_headers(static_cast<PhotonBall const*>(balls.get()),
                                          static_cast<uint16_t const*>(bits.get()), n,
                                          headers.get(), device->gpu->desc.stream),
                           (w + "deposits").c_str());
            }
            place(std::move(headers), n, m.policy, what);
            if (n) // an empty map queued no copy to wait for
                check_cuda(cudaStreamSynchronize(stream(*device->gpu)), "cudaStreamSynchronize");
        }
    } catch (...) {
        drain(device);
        clear();
        throw;
    }
    set(m);
}

CSKPhotonMapData GpuPhotonMap::arrays(GpuPhotonMap& tree, char const* what) const {
    uint32_t const n = data_.count, rb = data_.record_bytes;
    if (desc_.accel == CSK_GPU_ACCEL_NONE || !n)
        return data_;
    std::string const w = std::string(what) + ": ";
    try {
        DeviceMemory headers, records;
        headers.allocate(device, n * sizeof(PhotonHeader), 16, (w + "deposits").c_str());
        records.allocate(device, std::size_t{n} * rb, 16, (w + "records").c_str());
        apart(headers.get(), sizeof(PhotonHeader), header_offset(rb), n);
        apart(records.get(), rb, 0, n);
        CSKRadiusDesc own;
        cskRadiusDescInit(&own);
        own.policy = CSK_RADIUS_DEPOSITED;
        tree.make({sizeof(CSKGpuPhotonArrays), static_cast<CSKPhotonHeader const*>(headers.get()),
                   records.get(), data_.times, n, rb},
                  own, what);
    } catch (...) {
        drain(device);
        throw;
    }
    CSKPhotonMapData m = tree.data_;
    m.policy = data_.policy;
    m.generation = data_.generation;
    return m;
}

void GpuPhotonMap::download(CpuPhotonMap& cpu) const {
    if (cpu.data().generation == data_.generation)
        return; // no CUDA call
    Scope const scope(*device->gpu);
    try {
        GpuPhotonMap tree(device, walk_desc());
        CSKPhotonMapData const m = arrays(tree, "cskPhotonMapDownload");
        CpuPhotonMap::Arrays const a = cpu.receive(m);
        auto const read = [&](void* to, void const* from, std::size_t bytes) {
            if (from && bytes)
                read_back(device, to, from, bytes);
        };
        read(a.balls, m.balls, m.count * sizeof(PhotonBall));
        read(a.nodes, m.nodes, m.node_count * sizeof(PhotonNode));
        read(a.bits, m.host_bits, m.count * sizeof(uint16_t));
        read(a.records, m.records, std::size_t{m.count} * m.record_bytes);
        read(a.times, m.times, m.count * sizeof(PhotonTime));
        cpu.take(m);
    } catch (...) {
        cpu.clear();
        throw;
    }
}

// The tree of the source is built and freed in the source's context. The copy runs on this
// map's stream, by unified addressing (CUDA Programming Guide 3.4.2.1).
void GpuPhotonMap::copy_from(GpuPhotonMap const& from) {
    char const* const what = "cskPhotonMapCopyFrom";
    if (from.data_.generation == data_.generation)
        return;
    Scope const there(*from.device->gpu);
    GpuPhotonMap tree(from.device, walk_desc());
    take(desc_.accel == CSK_GPU_ACCEL_NONE ? from.arrays(tree, what) : from.data_, what);
}

// The per-iteration build of [Kern23 3.5] on the device. Under NONE or for Knn radii the photons
// are put in the order of their tree (gpu_tree.cu), where the Knn radii are found. With an accel
// the photons are interleaved and, except for PerQuery, the structure is built over their boxes.
void GpuPhotonMap::make(CSKGpuPhotonArrays const& a, CSKRadiusDesc const& radius,
                        char const* what) {
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    bool const walk = desc_.accel == CSK_GPU_ACCEL_NONE;
    bool const knn = radius.policy == CSK_RADIUS_KNN;
    CSKPhotonMapData made = empty_data();
    // The radius of every deposit, or -1 if each deposit has its own. Knn radii are found later.
    float const one = radius.policy == CSK_RADIUS_GLOBAL
                          ? csk::radius::global(radius.r0, radius.alpha, radius.pass,
                                                static_cast<int>(radius.dims))
                      : radius.policy == CSK_RADIUS_DEPOSITED ? -1.0f
                                                              : kInfinity;
    try {
        if (!walk)
            reserve(n, a.record_bytes, what);
        if (n) {
            void* const s = device->gpu->desc.stream;
            DeviceMemory headers, found;
            auto const allocate_headers = [&] {
                headers.allocate(device, n * sizeof(PhotonHeader), 16, (w + "deposits").c_str());
            };
            if (!walk && !knn) // Knn allocates them after its radii, which take the most memory
                allocate_headers();
            found.allocate(device, 2 * sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            check_cuda(cudaMemsetAsync(found.get(), 0, found.bytes(), stream(*device->gpu)),
                       "cudaMemsetAsync");
            check_cuda(check_deposits(a.headers, n, one, a.times, headers.get(),
                                      static_cast<uint32_t*>(found.get()), s),
                       (w + "the deposits' check").c_str());
            std::optional<GpuTree>
                tree; // built before the check is read back: the tree's readback waits for both
            if (walk || knn)
                tree.emplace(device, reinterpret_cast<PhotonHeader const*>(a.headers), n, kLeaf,
                             w + "the tree");
            uint32_t seen[2]; // a refused deposit, and the number of timed deposits
            read_back(device, seen, found.get(), sizeof(seen));
            if (seen[0])
                throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                              w + "a Deposited radius is NaN or negative, or a position or a "
                                  "time is not finite");
            if (tree) {
                DeviceMemory photons, bits, records, times;
                photons.allocate(device, n * sizeof(PhotonBall), 16, (w + "photons").c_str());
                bits.allocate(device, n * sizeof(uint16_t), 16, (w + "host bits").c_str());
                if (walk)
                    records.allocate(device, std::size_t{n} * a.record_bytes, 16,
                                     (w + "records").c_str());
                if (a.times)
                    times.allocate(device, n * sizeof(PhotonTime), 16, (w + "times").c_str());
                auto* const balls = static_cast<PhotonBall*>(photons.get());
                auto* const host_bits = static_cast<uint16_t*>(bits.get());
                check_cuda(photon_balls(a.headers, tree->order, n, one, balls, host_bits, s),
                           (w + "photons").c_str());
                tree->rows(a.records, a.record_bytes, walk ? records.get() : photons_.get(),
                           walk ? a.record_bytes : pitch_);
                if (a.times)
                    tree->rows(a.times, sizeof(PhotonTime), times.get(), sizeof(PhotonTime));
                if (knn)
                    find_radii(device, *tree, balls, n, static_cast<PhotonTime*>(times.get()),
                               seen[1], radius, w);
                if (walk) {
                    tree->climb(balls);
                    PhotonBox const root = tree->root();
                    std::memcpy(&made.root, &root, sizeof(root));
                    made.node_count = tree->node_count();
                    map_.items = std::move(photons);
                    map_.records = std::move(records);
                    host_bits_ = std::move(bits);
                    nodes_ = std::move(tree->nodes);
                } else {
                    tree.reset();
                    allocate_headers();
                    check_cuda(photon_headers(balls, host_bits, n, headers.get(), s),
                               (w + "deposits").c_str());
                }
                map_.times = std::move(times);
            } else {
                interleave(a.records, a.record_bytes, 0, n);
            }
            if (!walk)
                place(std::move(headers), n, radius.policy, what);
            check_cuda(cudaStreamSynchronize(stream(*device->gpu)), "cudaStreamSynchronize");
        }
    } catch (...) {
        drain(device);
        clear();
        throw;
    }
    made.count = n;
    made.record_bytes = a.record_bytes;
    made.generation = next_generation();
    made.policy = radius.policy;
    set(made);
}

void GpuPhotonMap::check(char const* what, uint32_t n, bool timed, CSKRadiusDesc const& r) const {
    bool const accel = desc_.accel != CSK_GPU_ACCEL_NONE;
    bool const knn = r.policy == CSK_RADIUS_KNN;
    auto const refuse = [&](bool refused, CSKError e, char const* why) {
        if (refused)
            throw Failure(e, std::string(what) + why);
    };
    refuse(timed && !knn, CSK_ERROR_UNSUPPORTED, ": timed deposits take the Knn policy only");
    static_assert(kKnnMost == 65, "the message names 64");
    refuse(knn && r.knn >= kKnnMost, CSK_ERROR_UNSUPPORTED,
           ": Knn radii of more than 64 neighbours need the CPU map");
    static_assert(kMaxItems == 1u << 27, "the message names it");
    refuse((!accel || knn) && n > kMaxItems, CSK_ERROR_CAPACITY,
           ": more than 2^27 deposits under NONE or Knn");
    GpuMap::check_capacity(*device->gpu, desc_, what, "deposits", n);
}

void GpuPhotonMap::build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* r) {
    char const* const what = "cskPhotonMapBuild";
    Scope const s(*device->gpu);
    empty();
    check_build(*this, store, r, what);
    auto& g = static_cast<GpuPhotonDeposits&>(*store);
    check(what, 0, g.desc().timed, *r); // refused arguments leave a failed store as it was
    g.take_failure();
    CSKGpuPhotonArrays const a = g.arrays();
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
    if (a->count && !(a->headers && (a->records || !a->record_bytes)))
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
    check(what, count != 0, g.desc().timed, *r); // the refusals that hold for any count
    // After a host function the library enters a Scope again (g.clear() enters its own): the
    // host may have changed the context, and a CUDA error of the host's is left to the host.
    run_passes(
        *device, g.run_photons, g.retrying, r->policy != CSK_RADIUS_KNN, count, [&] { empty(); },
        [&](uint64_t a, uint64_t b) {
            g.clear();
            trace(user, a, b);
        },
        [&] {
            Scope const back(*device->gpu);
            g.take_failure();
            CSKGpuPhotonArrays const a = g.arrays();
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

void GpuPhotonMap::find_pairs(CSKGpuRayQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                              void* user) const {
    Scope const s(*device->gpu);
    p.find(*this, q, use, user);
}

void GpuPhotonMap::empty() noexcept {
    map_.reset();
    nodes_.reset();
    host_bits_.reset();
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

void gpu_knn_radii(CSKDeviceImpl* gpu, PhotonMapView<uint8_t> const& m, uint32_t nodes,
                   uint32_t knn, float cap2, PhotonBall* balls) {
    Scope const scope(*gpu->gpu);
    DeviceMemory photons, tree, root;
    try {
        photons.upload(gpu, m.balls, m.n * sizeof(PhotonBall), "photon map: the Knn radii");
        tree.upload(gpu, m.nodes, nodes * sizeof(PhotonNode), "photon map: the Knn radii's nodes");
        root.upload(gpu, &m.root, sizeof(m.root), "photon map: the Knn radii's root");
        auto* const p = static_cast<PhotonBall*>(photons.get());
        PhotonMapView<uint8_t> on_device;
        on_device.balls = p;
        on_device.nodes = static_cast<PhotonNode const*>(tree.get());
        on_device.n = m.n;
        check_cuda(knn_radii(on_device, static_cast<PhotonBox const*>(root.get()), knn + 1, cap2, p,
                             gpu->gpu->desc.stream),
                   "photon map: the Knn radii's launch");
        read_back(gpu, balls, p, photons.bytes());
    } catch (...) {
        drain(gpu);
        throw;
    }
}

} // namespace detail
CSK_NAMESPACE_END
