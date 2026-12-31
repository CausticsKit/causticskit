// CausticsKit runtime: header-only C++ RAII wrappers over the C ABI. If the host includes
// OptiX 9's <optix_function_table.h> before this header (<optix.h> does, in host code),
// GpuDeviceDesc fills in the function table. With an earlier SDK, the host sets it.
#pragma once

#include <causticskit/causticskit.h>
#include <causticskit/core.h>
#include <causticskit/gpu.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
// The table the host defines (optix_function_table_definition.h), declared as in optix_stubs.h.
extern "C" OptixFunctionTable OPTIX_FUNCTION_TABLE_SYMBOL;
#define CSK_GPU_DESC_NAMESPACE OPTIX_CONCATENATE_ABI_VERSION(optix_abi, OPTIX_ABI_VERSION)
#else
#define CSK_GPU_DESC_NAMESPACE no_optix
#endif

CSK_NAMESPACE_BEGIN

// A reference-counted handle. Retain and Release are the C ABI's functions.
template <class H, void (*Retain)(H), void (*Release)(H)> class Handle {
  public:
    Handle() = default;
    explicit Handle(H h) : h_(h) {}
    Handle(Handle const& o) : h_(o.h_) {
        if (h_)
            Retain(h_);
    }
    Handle(Handle&& o) noexcept : h_(std::exchange(o.h_, nullptr)) {}
    Handle& operator=(Handle o) noexcept {
        std::swap(h_, o.h_);
        return *this;
    }
    ~Handle() {
        if (h_)
            Release(h_);
    }
    H get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }

  private:
    H h_ = nullptr;
};

struct DeviceDesc : CSKDeviceDesc {
    DeviceDesc() { cskDeviceDescInit(this); }
    static DeviceDesc defaults() { return {}; }
};

// What GpuDeviceDesc fills depends on the headers included before this one. Each variant has
// its own inline namespace, so translation units that differ keep the one-definition rule.
inline namespace CSK_GPU_DESC_NAMESPACE {
struct GpuDeviceDesc : CSKGpuDeviceDesc {
    GpuDeviceDesc() {
        cskGpuDeviceDescInit(this);
#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
        optix_function_table = &OPTIX_FUNCTION_TABLE_SYMBOL;
        optix_abi_version = OPTIX_ABI_VERSION;
#endif
    }
};
} // namespace CSK_GPU_DESC_NAMESPACE

class Device : public Handle<CSKDevice, cskRetainDevice, cskReleaseDevice> {
  public:
    Device() = default;
    explicit Device(DeviceDesc const& d) : Handle(cskNewDevice(&d)) {}
    explicit Device(CSKGpuDeviceDesc const& d) : Handle(cskNewGpuDevice(nullptr, &d)) {}
    Device(Device const& parent, CSKGpuDeviceDesc const& d)
        : Handle(cskNewGpuDevice(parent.get(), &d)) {}

    // The calling thread's first error since its last call. Clears it.
    CSKError error(std::string* message = nullptr) const {
        char const* m = nullptr;
        CSKError const e = cskDeviceGetError(get(), &m);
        if (message)
            *message = m ? m : "";
        return e;
    }
    bool supports(char const* feature) const { return cskDeviceSupports(get(), feature); }
    // CSK_MEMORY_BUDGET_AUTO, 0 (unlimited) or bytes, for later reservations.
    bool set_memory_budget(int64_t bytes) { return cskDeviceSetMemoryBudget(get(), bytes); }
    double stat(char const* name) const {
        double v = 0.0;
        return cskDeviceGetStat(get(), name, &v) ? v : 0.0;
    }
};

// The structs of the C ABI have the layouts of the core's types.
static_assert(sizeof(CSKPhotonHeader) == sizeof(PhotonHeader) &&
                  offsetof(CSKPhotonHeader, host_bits) == offsetof(PhotonHeader, host_bits),
              "the C ABI's deposit");
static_assert(sizeof(CSKPhotonBall) == sizeof(PhotonBall) &&
                  offsetof(CSKPhotonBall, radius) == offsetof(PhotonBall, radius),
              "the C ABI's photon");
static_assert(sizeof(CSKPhotonBox) == sizeof(PhotonBox) &&
                  offsetof(CSKPhotonBox, radius) == offsetof(PhotonBox, radius) &&
                  offsetof(CSKPhotonBox, csk_word) == offsetof(PhotonBox, csk_word) &&
                  sizeof(CSKPhotonNode) == sizeof(PhotonNode),
              "the C ABI's tree");
static_assert(sizeof(CSKBeamHeader) == sizeof(beam::Header) &&
                  offsetof(CSKBeamHeader, host_bits) == offsetof(beam::Header, host_bits) &&
                  offsetof(CSKBeamHeader, cone_slope) == offsetof(beam::Header, cone_slope),
              "the C ABI's beam");
static_assert(sizeof(CSKPhotonTime) == sizeof(PhotonTime), "the C ABI's time");
static_assert(sizeof(CSKGuidePair) == sizeof(guide::Pair), "the C ABI's pair");
static_assert(sizeof(CSKBeamQuery) == sizeof(beam::Query) &&
                  offsetof(CSKBeamQuery, time) == offsetof(beam::Query, time),
              "the C ABI's beam query");
static_assert(sizeof(CSKBeamHit) == sizeof(beam::Hit), "the C ABI's beam hit");
static_assert(sizeof(CSKBeamPointHit) == sizeof(beam::PointHit) &&
                  offsetof(CSKBeamPointHit, k) == offsetof(beam::PointHit, k),
              "the C ABI's point hit");
static_assert(sizeof(CSKRayQuery) == sizeof(RayQuery) &&
                  offsetof(CSKRayQuery, t0) == offsetof(RayQuery, t0) &&
                  offsetof(CSKRayQuery, time) == offsetof(RayQuery, time),
              "the C ABI's ray query");

// The fields of CSKDepositsDesc, except record_bytes, which is sizeof(R).
struct DepositsDesc {
    bool timed = false;
    int64_t capacity = 0;
    uint32_t slots = 0;
};

namespace detail {

inline beam::PixelFootprint footprint(CSKPixelFootprint const& f) {
    return {{f.eye[0], f.eye[1], f.eye[2]}, f.angle, f.width};
}

// Records cross the C ABI as bytes, into the library's arrays, which malloc aligns (not
// __STDCPP_DEFAULT_NEW_ALIGNMENT__, which follows the host's flags).
template <class R> constexpr bool is_record() {
    static_assert(std::is_trivially_copyable_v<R>, "records cross the C ABI as bytes");
    static_assert(alignof(R) <= alignof(std::max_align_t),
                  "a record needs no more alignment than malloc gives (max_align_t)");
    return true;
}

// The C calls of a store of headers H.
template <class H> struct StoreApi;
template <> struct StoreApi<PhotonHeader> {
    using C = CSKPhotonDeposits;
    using Header = CSKPhotonHeader;
    static constexpr auto make = cskNewPhotonDeposits;
    static constexpr auto retain = cskRetainPhotonDeposits;
    static constexpr auto release = cskReleasePhotonDeposits;
    static constexpr auto append = cskPhotonDepositsAppend;
    static constexpr auto clear = cskPhotonDepositsClear;
    static constexpr auto count = cskPhotonDepositsGetCount;
    static constexpr auto capacity = cskPhotonDepositsGetCapacity;
    static constexpr auto failed = cskPhotonDepositsHasFailed;
    static constexpr auto download = cskPhotonDepositsDownload;
};
template <> struct StoreApi<beam::Header> {
    using C = CSKBeamDeposits;
    using Header = CSKBeamHeader;
    static constexpr auto make = cskNewBeamDeposits;
    static constexpr auto retain = cskRetainBeamDeposits;
    static constexpr auto release = cskReleaseBeamDeposits;
    static constexpr auto append = cskBeamDepositsAppend;
    static constexpr auto clear = cskBeamDepositsClear;
    static constexpr auto count = cskBeamDepositsGetCount;
    static constexpr auto capacity = cskBeamDepositsGetCapacity;
    static constexpr auto failed = cskBeamDepositsHasFailed;
    static constexpr auto download = cskBeamDepositsDownload;
};

template <class H>
using StoreHandle = Handle<typename StoreApi<H>::C, StoreApi<H>::retain, StoreApi<H>::release>;

// A store of the host's records R with headers H, which a map's build takes. Any thread may
// fill a block of a CPU store, one thread at a time per block, and a build takes the blocks in
// block order. A block buffers its deposits, so flush or destroy every block before the build.
// A store past its capacity or budget drops what is pushed, and its build fails with that
// error. The slots of a GPU store are filled by the host's device code (the derived classes).
template <class R, class H> class Deposits : public StoreHandle<H> {
    static_assert(is_record<R>());
    using Api = StoreApi<H>;

  public:
    Deposits() = default;
    explicit Deposits(Device const& d, DepositsDesc const& desc = {})
        : StoreHandle<H>(make(d, desc)), timed_(desc.timed) {}

    class Block {
      public:
        Block(Deposits const& s, uint32_t block) : s_(s), block_(block) {}
        Block(Block const&) = delete;
        Block& operator=(Block const&) = delete;
        Block(Block&&) = default;
        ~Block() { flush(); }

        // Takes only the store's own kind of deposit, so a braced initialiser is unambiguous.
        void
        push(std::conditional_t<std::is_same_v<H, PhotonHeader>, Deposit, beam::Header> const& d,
             R const& rec, PhotonTime t = {}) {
            if constexpr (std::is_same_v<H, PhotonHeader>) {
                PhotonHeader n;
                n.pos = d.pos;
                n.radius = d.radius;
                n.host_bits = d.host_bits;
                h_.push_back(n);
            } else {
                h_.push_back(d);
            }
            r_.push_back(rec);
            if (s_.timed_)
                t_.push_back(t);
            if (h_.size() == kBatch)
                flush();
        }
        // False if the append fails. True if nothing is buffered, even on a failed store.
        bool flush() {
            bool const ok =
                h_.empty() ||
                Api::append(s_.get(), block_,
                            reinterpret_cast<typename Api::Header const*>(h_.data()), r_.data(),
                            s_.timed_ ? reinterpret_cast<CSKPhotonTime const*>(t_.data()) : nullptr,
                            static_cast<uint32_t>(h_.size()));
            h_.clear();
            r_.clear();
            t_.clear();
            return ok;
        }

      private:
        static constexpr std::size_t kBatch = 256;
        Deposits s_;
        uint32_t block_;
        std::vector<H> h_;
        std::vector<R> r_;
        std::vector<PhotonTime> t_;
    };
    Block block(uint32_t b) const { return Block(*this, b); }

    // Empties the store and clears its failure.
    bool clear() { return Api::clear(this->get()); }
    int64_t count() const { return Api::count(this->get()); }
    int64_t capacity() const { return Api::capacity(this->get()); }
    bool failed() const { return Api::failed(this->get()); }
    // Moves a GPU store into a block of a CPU store. If the copy fails, the GPU store is kept
    // for a retry. If `into` refuses the deposits, they are dropped.
    bool download(Deposits const& into, uint32_t block) {
        return Api::download(this->get(), into.get(), block);
    }

  private:
    static typename Api::C make(Device const& d, DepositsDesc const& desc) {
        CSKDepositsDesc dd;
        cskDepositsDescInit(&dd);
        dd.record_bytes = sizeof(R);
        dd.timed = desc.timed;
        dd.capacity = desc.capacity;
        dd.slots = desc.slots;
        return Api::make(d.get(), &dd);
    }

    bool timed_ = false;
};

} // namespace detail

// The deposits of a GPU photon store, or the host's own arrays: `count` items in device memory.
template <class R> struct PhotonArrays {
    PhotonHeader const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // null unless timed
    uint32_t count = 0;
};

// A store's deposits by index. When the store serves as queries, query(k) indexes them.
template <class R> Records<R> records(PhotonArrays<R> const& a) {
    if (!a.headers)
        return {};
    return {reinterpret_cast<unsigned char const*>(a.records),
            reinterpret_cast<unsigned char const*>(a.headers) + offsetof(PhotonHeader, host_bits),
            sizeof(R), sizeof(PhotonHeader)};
}

// The beams of a GPU beam store, or the host's own arrays: `count` items in device memory.
template <class R> struct BeamArrays {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint32_t count = 0;
};

// Photon deposits of the host's record R, which must be trivially copyable and need no more
// alignment than malloc gives.
template <class R> class PhotonDeposits : public detail::Deposits<R, PhotonHeader> {
  public:
    using detail::Deposits<R, PhotonHeader>::Deposits;

    // GPU: the slots' device pointers, for the host's launch params.
    PhotonSlots<R> slots() const {
        CSKGpuPhotonSlots s{};
        if (!cskPhotonDepositsGetSlots(this->get(), &s))
            return {};
        return {reinterpret_cast<PhotonHeader*>(s.headers), static_cast<R*>(s.records),
                reinterpret_cast<PhotonTime*>(s.times), s.stored, s.n};
    }
    // GPU: appends the stored slots among [0, count) to the store.
    bool compact(uint32_t count) { return cskPhotonDepositsCompact(this->get(), count); }
    // GPU: the store's arrays. Empty while the store has failed.
    PhotonArrays<R> arrays() const {
        CSKGpuPhotonArrays a{};
        cskPhotonDepositsGetArrays(this->get(), &a);
        return {reinterpret_cast<PhotonHeader const*>(a.headers), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
};

// Beams of the host's record R.
template <class R> class BeamDeposits : public detail::Deposits<R, beam::Header> {
  public:
    using detail::Deposits<R, beam::Header>::Deposits;

    // GPU: the slots. Take them again after a compact that grew them.
    BeamSlots<R> slots() const {
        CSKGpuBeamSlots s{};
        if (!cskBeamDepositsGetSlots(this->get(), &s))
            return {};
        return {reinterpret_cast<beam::Header*>(s.headers),
                static_cast<R*>(s.records),
                reinterpret_cast<PhotonTime*>(s.times),
                s.keys,
                s.count,
                s.n};
    }
    // GPU: appends the wave's beams. False with CSK_ERROR_CAPACITY if the wave outgrew its
    // slots: the slots have grown, so take slots() again and append the wave again.
    bool compact() { return cskBeamDepositsCompact(this->get()); }
    BeamArrays<R> arrays() const {
        CSKGpuBeamArrays a{};
        cskBeamDepositsGetArrays(this->get(), &a);
        return {reinterpret_cast<beam::Header const*>(a.headers), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
};

// A radius policy; `desc` is what crosses the C ABI.
struct Radius {
    CSKRadiusDesc desc;

    Radius() { cskRadiusDescInit(&desc); }
    static Radius knn(uint32_t np = 16, float max_radius = 3.40282347e38f) {
        Radius r;
        r.desc.knn = np;
        r.desc.max_radius = max_radius;
        return r;
    }
    static Radius global(float r0, float alpha, uint32_t pass, uint32_t dims = 2) {
        Radius r;
        r.desc.policy = CSK_RADIUS_GLOBAL;
        r.desc.r0 = r0;
        r.desc.alpha = alpha;
        r.desc.pass = pass;
        r.desc.dims = dims;
        return r;
    }
    static Radius per_query() {
        Radius r;
        r.desc.policy = CSK_RADIUS_PER_QUERY;
        return r;
    }
    static Radius deposited() {
        Radius r;
        r.desc.policy = CSK_RADIUS_DEPOSITED;
        return r;
    }
};

// The points of a find or pick. The host fills them, or they are the deposits of a GPU store,
// each clipped at its radius (0: no clip).
struct GpuQueries : CSKGpuQueries {
    GpuQueries() { cskGpuQueriesInit(this); }
    template <class R> explicit GpuQueries(PhotonArrays<R> const& a) : GpuQueries() {
        x = a.headers ? &a.headers->pos.x : nullptr;
        r = a.headers ? &a.headers->radius : nullptr;
        x_stride = r_stride = sizeof(PhotonHeader);
        count = a.count;
    }
};
struct GpuBeamQueries : CSKGpuBeamQueries {
    GpuBeamQueries() { cskGpuBeamQueriesInit(this); }
};
// Camera segments in device memory, as RayQuery, which has the layout of CSKRayQuery.
struct GpuRayQueries : CSKGpuRayQueries {
    GpuRayQueries() { cskGpuRayQueriesInit(this); }
    GpuRayQueries(RayQuery const* q, uint32_t n) : GpuRayQueries() {
        queries = reinterpret_cast<CSKRayQuery const*>(q);
        count = n;
    }
};
struct GpuPickDesc : CSKGpuPickDesc {
    GpuPickDesc() { cskGpuPickDescInit(this); }
};

// The buffer where a find leaves its pairs. Finds grow it as needed.
class GpuPairs : public Handle<CSKGpuPairs, cskRetainGpuPairs, cskReleaseGpuPairs> {
  public:
    GpuPairs() = default;
    explicit GpuPairs(Device const& d, uint32_t capacity = 0)
        : Handle(cskNewGpuPairs(d.get(), capacity)) {}

    // The pairs of the last batch, in device memory.
    PairsView view() const {
        CSKGpuPairsData d{};
        cskGpuPairsGetData(get(), &d);
        return {d.pairs, d.count};
    }
};

namespace detail {
// Adapts a C++ callable f(first, last) to a CSKRangeFunction.
template <class F> void range(void* u, uint64_t a, uint64_t b) {
    (*static_cast<F*>(u))(a, b);
}
// A map's view from its data (PhotonMap::view). R is the record type, or unsigned char.
template <class R> PhotonMapView<R> view(CSKPhotonMapData const& d) {
    PhotonMapView<R> m{reinterpret_cast<PhotonBall const*>(d.balls),
                       static_cast<R const*>(d.records),
                       reinterpret_cast<PhotonTime const*>(d.times),
                       d.host_bits,
                       reinterpret_cast<PhotonNode const*>(d.nodes),
                       {},
                       d.count,
                       d.policy == CSK_RADIUS_PER_QUERY};
    std::memcpy(static_cast<void*>(&m.root), &d.root, sizeof(m.root));
    return m;
}
} // namespace detail

class Guide;

struct PhotonMapDesc : CSKPhotonMapDesc {
    PhotonMapDesc() { cskPhotonMapDescInit(this); }
};

class PhotonMap : public Handle<CSKPhotonMap, cskRetainPhotonMap, cskReleasePhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(Device const& d, PhotonMapDesc const& desc = {})
        : Handle(cskNewPhotonMap(d.get(), &desc)) {}

    // Builds the map from the store's deposits, which it takes. Deposits still buffered in a
    // block are not taken. On failure the map is empty and the device's error is set.
    template <class R> bool build(PhotonDeposits<R> const& s, Radius const& r) {
        return cskPhotonMapBuild(get(), s.get(), &r.desc);
    }
    // GPU: builds from the host's own arrays, which the map copies.
    template <class R> bool build(PhotonArrays<R> const& a, Radius const& r) {
        CSKGpuPhotonArrays const c{sizeof(c), reinterpret_cast<CSKPhotonHeader const*>(a.headers),
                                   a.records, reinterpret_cast<CSKPhotonTime const*>(a.times),
                                   a.count,   sizeof(R)};
        return cskPhotonMapBuildArrays(get(), &c, &r.desc);
    }
    // Runs photons [0, count) in as many builds as memory allows: trace(first, last) deposits
    // a range, the map is built and use(first, last) reads it (cskPhotonMapRunPasses).
    template <class R, class T, class U>
    bool run_passes(PhotonDeposits<R> const& s, uint64_t count, Radius const& r, T&& trace,
                    U&& use) {
        struct F {
            T& trace;
            U& use;
        } f{trace, use};
        return cskPhotonMapRunPasses(
            get(), s.get(), &r.desc, count,
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->trace(a, b); },
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); }, &f);
    }
    void clear() { cskPhotonMapClear(get()); }

    // GPU: copies a CPU map into this map, this map into a CPU map, or another GPU map into
    // this map. Each call waits for the device.
    bool upload(PhotonMap const& cpu) { return cskPhotonMapUpload(get(), cpu.get()); }
    bool download(PhotonMap& cpu) const { return cskPhotonMapDownload(get(), cpu.get()); }
    bool copy_from(PhotonMap const& from) { return cskPhotonMapCopyFrom(get(), from.get()); }
    // GPU: finds every (query, deposit) pair that csk::gather would visit, in batches.
    // use(first, last) reads the pairs of each batch (GpuPairs::view) in device work.
    template <class U> bool find_pairs(GpuQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskPhotonMapFindPairs(get(), &q, p.get(), detail::range<F>,
                                     const_cast<void*>(static_cast<void const*>(&use)));
    }
    // GPU: finds every (segment, deposit) pair that csk::gather_ray would visit, in the same
    // batches. The host's kernel weighs pair k with ray_visit(view<R>(), deposit(k), its
    // query, kernel), or with photons<R>() in place of view<R>() for an IAS or GAS map.
    template <class U> bool find_pairs(GpuRayQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskPhotonMapFindRayPairs(get(), &q, p.get(), detail::range<F>,
                                        const_cast<void*>(static_cast<void const*>(&use)));
    }
    // GPU: queues a pick of one deposit per query, as csk::pick, with credits if the desc asks.
    bool pick(GpuQueries const& q, GpuPickDesc const& d, Guide const* g = nullptr) const;

    // What the core's lookups (csk::gather, csk::pick) read, for a CPU map or a GPU NONE map
    // (in device memory). Empty if R is not the map's record or the map has an IAS or GAS.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKPhotonMapData const d = data();
        if (d.count && (!d.balls || d.record_bytes != sizeof(R)))
            return {};
        return detail::view<R>(d);
    }
    // The deposits by index (record and host bits), e.g. for the deposit of a pair, with any
    // accel. Empty if R is not the map's record.
    template <class R> Records<R> records() const {
        static_assert(detail::is_record<R>());
        static_assert(alignof(R) <= 8, "a GPU map's record needs at most 8 B alignment");
        CSKPhotonMapData const d = data();
        if (!d.count || d.record_bytes != sizeof(R))
            return {};
        if (d.photons) {
            // CSKPhotonMapData's layout: the header at the record's size rounded up to 4 B
            constexpr uint32_t header = (sizeof(R) + 3) / 4 * 4,
                               stride = header + sizeof(PhotonHeader);
            auto const p = static_cast<unsigned char const*>(d.photons);
            return {p, p + header + offsetof(PhotonHeader, host_bits), stride, stride};
        }
        return {static_cast<unsigned char const*>(d.records),
                reinterpret_cast<unsigned char const*>(d.host_bits), sizeof(R), sizeof(uint16_t)};
    }
    // The map as the programs of csk::optix read it (IAS or GAS). Empty if R is not the map's
    // record or the map has no structure (NONE, PerQuery).
    template <class R> optix::Photons<R> photons() const {
        static_assert(detail::is_record<R>());
        CSKPhotonMapData const d = data();
        if (d.count && (!d.handle || d.record_bytes != sizeof(R)))
            return {};
        return {static_cast<optix::Photon<R> const*>(d.photons),
                reinterpret_cast<PhotonTime const*>(d.times), d.handle, d.count};
    }
    uint64_t handle() const { return data().handle; }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }

  private:
    CSKPhotonMapData data() const {
        CSKPhotonMapData d{};
        cskPhotonMapGetData(get(), &d);
        return d;
    }
};

// Photon culling (cull.h): a mask whose cells suit lookups of radius up to `radius`.
class CullMask : public Handle<CSKCullMask, cskRetainCullMask, cskReleaseCullMask> {
  public:
    CullMask() = default;
    CullMask(Device const& d, float radius) : Handle(cskNewCullMask(d.get(), radius)) {}

    // Unmarks every cell; call it between passes. On a GPU device it is queued on the stream.
    bool clear() { return cskCullMaskClear(get()); }
    // The view that marks and tests, in the device's memory. Without a mask it is the default
    // view, which keeps every photon.
    CullMaskView view() const {
        CSKCullMaskData d{};
        if (!cskCullMaskGetData(get(), &d))
            return {};
        return {d.bits, d.inv_cell};
    }
};

struct GuideDesc : CSKGuideDesc {
    GuideDesc() { cskGuideDescInit(this); }
    // Pairs [CK20 4.1-4.3]: priors[e * n_casters + c] is for emitter e and caster c. Also set
    // n_photons, the photons per pass, for smaller tiles when photons are few (tile_res).
    static GuideDesc pairs(CSKEmitter const* emitters, uint32_t n_emitters,
                           CSKCaster const* casters, uint32_t n_casters, float const* priors,
                           uint32_t tile_res = 16) {
        GuideDesc g;
        g.kind = CSK_GUIDE_PAIRS;
        g.emitters = emitters;
        g.n_emitters = n_emitters;
        g.casters = casters;
        g.n_casters = n_casters;
        g.weights = priors;
        g.tile_res = tile_res;
        return g;
    }
    // Pairs without casters (CSKCaster): lights 0 to n_lights - 1, weighted by light_weights,
    // e.g. their powers. The desc points only at the weights. Set n_photons as for pairs.
    static GuideDesc caster_free(float const* light_weights, uint32_t n_lights,
                                 uint32_t tile_res = 16) {
        GuideDesc g;
        g.kind = CSK_GUIDE_PAIRS;
        g.n_emitters = n_lights;
        g.weights = light_weights;
        g.tile_res = tile_res;
        return g;
    }
    // Power: lights in proportion to their powers [Jen96].
    static GuideDesc power(CSKEmitter const* emitters, uint32_t n_emitters, float const* powers) {
        GuideDesc g;
        g.kind = CSK_GUIDE_POWER;
        g.emitters = emitters;
        g.n_emitters = n_emitters;
        g.weights = powers;
        return g;
    }
};

namespace detail {
// A guide's views over its data, in its device's memory.
inline guide::GuideView guide_view(CSKGuideData const& d) {
    guide::GuideView v;
    v.kind = static_cast<guide::Kind>(d.kind);
    v.pairs = reinterpret_cast<guide::Pair const*>(d.pairs);
    v.n_pairs = d.n_pairs;
    v.cells = d.cells;
    v.table = {d.table_func,     d.table_cdf, d.table_row_int, d.table_marg_cdf,
               d.table_marg_int, d.table_nu,  d.table_nv};
    v.power = d.power;
    v.power_cdf = d.power_cdf;
    v.power_int = d.power_int;
    v.lights = d.lights;
    v.infinite = d.infinite;
    v.n_lights = d.n_lights;
    return v;
}
inline guide::FeedbackView feedback_view(CSKGuideData const& d) {
    return {d.feedback_surface, d.feedback_beam, d.n_feedback};
}
} // namespace detail

class Guide : public Handle<CSKGuide, cskRetainGuide, cskReleaseGuide> {
  public:
    static constexpr uint32_t kBothChannels = 1u << CSK_CHANNEL_SURFACE | 1u << CSK_CHANNEL_BEAM;

    Guide() = default;
    explicit Guide(Device const& d) : Handle(cskNewGuide(d.get())) {}

    bool build(GuideDesc const& g) { return cskGuideBuild(get(), &g); }
    // Call before photon pass k >= 1 (cskGuideUpdate).
    bool update(uint32_t k) { return cskGuideUpdate(get(), k); }
    bool reset() { return cskGuideReset(get()); }

    // For a GPU guide. `from` and `into` are CPU guides.
    bool upload(Guide const& from,
                uint32_t parts = CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK) {
        return cskGuideUpload(get(), from.get(), parts);
    }
    bool collect(Guide const& into, uint32_t channels = kBothChannels) {
        return cskGuideCollect(get(), into.get(), channels);
    }
    bool discard() { return cskGuideDiscard(get()); }
    uint32_t generation() const {
        CSKGuideData d{};
        return cskGuideGetData(get(), &d) ? d.generation : 0;
    }

    // In the device's memory, valid until the next build, update, reset or upload.
    guide::GuideView view() const {
        CSKGuideData d{};
        return cskGuideGetData(get(), &d) ? detail::guide_view(d) : guide::GuideView{};
    }
    guide::FeedbackView feedback() const {
        CSKGuideData d{};
        return cskGuideGetData(get(), &d) ? detail::feedback_view(d) : guide::FeedbackView{};
    }
};

inline bool PhotonMap::pick(GpuQueries const& q, GpuPickDesc const& d, Guide const* g) const {
    return cskPhotonMapPick(get(), &q, &d, g ? g->get() : nullptr);
}

struct BeamMapDesc : CSKBeamMapDesc {
    BeamMapDesc() { cskBeamMapDescInit(this); }
};

class BeamMap : public Handle<CSKBeamMap, cskRetainBeamMap, cskReleaseBeamMap> {
  public:
    BeamMap() = default;
    explicit BeamMap(Device const& d, BeamMapDesc const& desc = {})
        : Handle(cskNewBeamMap(d.get(), &desc)) {}

    // As PhotonMap::build.
    template <class R> bool build(BeamDeposits<R> const& s) {
        return cskBeamMapBuild(get(), s.get());
    }
    // GPU: builds from the host's own arrays, which the map copies.
    template <class R> bool build(BeamArrays<R> const& a) {
        CSKGpuBeamArrays const c{sizeof(c), reinterpret_cast<CSKBeamHeader const*>(a.headers),
                                 a.records, reinterpret_cast<CSKPhotonTime const*>(a.times),
                                 a.count,   sizeof(R)};
        return cskBeamMapBuildArrays(get(), &c);
    }
    void clear() { cskBeamMapClear(get()); }
    // As for PhotonMap.
    bool upload(BeamMap const& cpu) { return cskBeamMapUpload(get(), cpu.get()); }
    bool download(BeamMap& cpu) const { return cskBeamMapDownload(get(), cpu.get()); }
    bool copy_from(BeamMap const& from) { return cskBeamMapCopyFrom(get(), from.get()); }
    // GPU: finds every (query, beam) pair that gather would visit, as PhotonMap::find_pairs.
    template <class U> bool find_pairs(GpuBeamQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskBeamMapFindPairs(get(), &q, p.get(), detail::range<F>,
                                   const_cast<void*>(static_cast<void const*>(&use)));
    }
    // The same for points: every (point, beam) pair that gather(Query) would visit.
    template <class U> bool find_pairs(GpuQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskBeamMapFindPointPairs(get(), &q, p.get(), detail::range<F>,
                                        const_cast<void*>(static_cast<void const*>(&use)));
    }
    // The map's view, in its device's memory. Empty if R is not the map's record.
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {reinterpret_cast<beam::Header const*>(d.headers),
                static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times),
                d.count,
                static_cast<beam::GpuPiece const*>(d.pieces),
                detail::footprint(d.pixel_footprint),
                d.instanced};
    }
    uint64_t handle() const { return data().handle; }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }
    // CPU: calls visit(i, hit, time weight) for every beam that the window meets. Any thread.
    template <class V> bool gather(beam::Query const& q, V&& visit) const {
        using F = std::remove_reference_t<V>;
        auto const call = [](void* u, uint32_t i, CSKBeamHit const* h, float kt) {
            (*static_cast<F*>(u))(i, *reinterpret_cast<beam::Hit const*>(h), kt);
        };
        return cskBeamMapGather(get(), reinterpret_cast<CSKBeamQuery const*>(&q), call,
                                const_cast<void*>(static_cast<void const*>(&visit)));
    }
    // CPU: calls visit(i, hit, time weight) for every beam whose kernel holds q.x [Jar11 6.2].
    // Any thread.
    template <class V> bool gather(Query const& q, V&& visit) const {
        using F = std::remove_reference_t<V>;
        auto const call = [](void* u, uint32_t i, CSKBeamPointHit const* h, float kt) {
            (*static_cast<F*>(u))(i, *reinterpret_cast<beam::PointHit const*>(h), kt);
        };
        CSKPointQuery const c{{q.x.x, q.x.y, q.x.z}, q.time, q.r};
        return cskBeamMapGatherPoint(get(), &c, call,
                                     const_cast<void*>(static_cast<void const*>(&visit)));
    }

  private:
    CSKBeamMapData data() const {
        CSKBeamMapData d{};
        cskBeamMapGetData(get(), &d);
        return d;
    }
};

CSK_NAMESPACE_END

#undef CSK_GPU_DESC_NAMESPACE
