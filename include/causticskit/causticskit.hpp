// CausticsKit runtime: header-only C++ RAII over the C ABI. A host that includes OptiX 9's
// <optix_function_table.h> before this one (a host compiler's <optix.h> does) gets GpuDeviceDesc
// with its function table; an earlier SDK's host sets it itself.
#pragma once

#include <causticskit/causticskit.h>
#include <causticskit/core.h>
#include <causticskit/gpu.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
// optix_stubs.h's declaration of the table the host defines (optix_function_table_definition.h).
extern "C" OptixFunctionTable OPTIX_FUNCTION_TABLE_SYMBOL;
#define CSK_GPU_DESC_NAMESPACE OPTIX_CONCATENATE_ABI_VERSION(optix_abi, OPTIX_ABI_VERSION)
#else
#define CSK_GPU_DESC_NAMESPACE no_optix
#endif

CSK_NAMESPACE_BEGIN

// A reference-counted handle; Retain and Release are the C ABI's.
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

// What GpuDeviceDesc fills depends on the headers included before this one, so each variant has
// a name of its own: translation units that differ define no entity two ways [basic.def.odr].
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
    // A GPU device, with a CPU parent or none.
    explicit Device(CSKGpuDeviceDesc const& d) : Handle(cskNewGpuDevice(nullptr, &d)) {}
    Device(Device const& parent, CSKGpuDeviceDesc const& d)
        : Handle(cskNewGpuDevice(parent.get(), &d)) {}

    // The first error since the last call; clears it.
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

// The C ABI's structs are the core's types.
static_assert(sizeof(CSKPhotonHeader) == sizeof(PhotonNode) &&
                  offsetof(CSKPhotonHeader, host_bits) == offsetof(PhotonNode, host_bits),
              "the C ABI's node");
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

// CSKDepositsDesc's fields but record_bytes, which is the record's size.
struct DepositsDesc {
    bool timed = false;
    int64_t capacity = 0;
    uint32_t slots = 0;
};

namespace detail {

inline beam::PixelFootprint footprint(CSKPixelFootprint const& f) {
    return {{f.eye[0], f.eye[1], f.eye[2]}, f.angle};
}

// Records cross the C ABI as bytes, into the library's arrays, aligned as malloc's; the host's
// __STDCPP_DEFAULT_NEW_ALIGNMENT__ follows its own flags.
template <class R> constexpr bool is_record() {
    static_assert(std::is_trivially_copyable_v<R>, "records cross the C ABI as bytes");
    static_assert(alignof(R) <= alignof(std::max_align_t),
                  "a record needs no more alignment than malloc gives (max_align_t)");
    return true;
}

// The C calls of a store of headers H.
template <class H> struct StoreApi;
template <> struct StoreApi<PhotonNode> {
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

// A store of the host's record R and headers H, which a map's build takes. A CPU store's blocks
// are filled from any threads, each by one thread at a time, and taken in block order; a block
// buffers and appends when it is flushed or destroyed, so every block is flushed or destroyed
// before the build. A store past its capacity or budget drops what is pushed, and its build
// fails with that error. A GPU store's slots are filled by the host's device code (the derived
// classes).
template <class R, class H> class Deposits : public StoreHandle<H> {
    static_assert(is_record<R>());
    using Api = StoreApi<H>;

  public:
    Deposits() = default;
    explicit Deposits(Device const& d, DepositsDesc const& desc = {})
        : StoreHandle<H>(make(d, desc)), timed_(desc.timed) {}

    // A CPU store's block.
    class Block {
      public:
        Block(Deposits const& s, uint32_t block) : s_(s), block_(block) {}
        Block(Block const&) = delete;
        Block& operator=(Block const&) = delete;
        Block(Block&&) = default;
        ~Block() { flush(); }

        // Only the store's own kind is taken, so a braced deposit is unambiguous.
        void push(std::conditional_t<std::is_same_v<H, PhotonNode>, Deposit, beam::Header> const& d,
                  R const& rec, PhotonTime t = {}) {
            if constexpr (std::is_same_v<H, PhotonNode>) {
                PhotonNode n;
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
        // False once the store has failed.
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

    // Empties the store and ends its failure.
    bool clear() { return Api::clear(this->get()); }
    int64_t count() const { return Api::count(this->get()); }
    int64_t capacity() const { return Api::capacity(this->get()); }
    bool failed() const { return Api::failed(this->get()); }
    // A GPU store into a CPU one's block: where the copy fails, kept for a retry; where `into`
    // refuses, dropped.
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

// A GPU photon store's deposits, or the host's own: count in device memory.
template <class R> struct PhotonArrays {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // timed
    uint32_t count = 0;
};

// Deposits by index, as a map's records<R>() gives a pair's: a query's (query(k)).
template <class R> Records<R> records(PhotonArrays<R> const& a) {
    return {reinterpret_cast<unsigned char const*>(a.records),
            reinterpret_cast<unsigned char const*>(a.nodes), sizeof(R), sizeof(PhotonNode)};
}

// A GPU beam store's beams, or the host's own: count in device memory.
template <class R> struct BeamArrays {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint32_t count = 0;
};

// Photon deposits of the host's record R, which must be trivially copyable and need no more
// alignment than malloc gives.
template <class R> class PhotonDeposits : public detail::Deposits<R, PhotonNode> {
  public:
    using detail::Deposits<R, PhotonNode>::Deposits;

    // GPU: the slots' device pointers, for the host's launch params.
    PhotonSlots<R> slots() const {
        CSKGpuPhotonSlots s{};
        if (!cskPhotonDepositsGetSlots(this->get(), &s))
            return {};
        return {reinterpret_cast<PhotonNode*>(s.nodes), static_cast<R*>(s.records),
                reinterpret_cast<PhotonTime*>(s.times), s.stored, s.n};
    }
    // GPU: appends the stored slots of [0, count).
    bool compact(uint32_t count) { return cskPhotonDepositsCompact(this->get(), count); }
    // GPU: the store; empty while it has failed.
    PhotonArrays<R> arrays() const {
        CSKGpuPhotonArrays a{};
        cskPhotonDepositsGetArrays(this->get(), &a);
        return {reinterpret_cast<PhotonNode const*>(a.nodes), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
};

// Beams of the host's record R.
template <class R> class BeamDeposits : public detail::Deposits<R, beam::Header> {
  public:
    using detail::Deposits<R, beam::Header>::Deposits;

    // GPU: taken again after a compact that grew them.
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
    // GPU: false with CSK_ERROR_CAPACITY where the wave outgrew its slots, which it grew: take
    // slots() again and append the wave anew.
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

// The points of a find or pick, filled by the host, or a GPU store's deposits, each clipped at
// its radius (0: unclipped).
struct GpuQueries : CSKGpuQueries {
    GpuQueries() { cskGpuQueriesInit(this); }
    template <class R> explicit GpuQueries(PhotonArrays<R> const& a) : GpuQueries() {
        x = a.nodes ? &a.nodes->pos.x : nullptr;
        r = a.nodes ? &a.nodes->radius : nullptr;
        x_stride = r_stride = sizeof(PhotonNode);
        count = a.count;
    }
};
struct GpuBeamQueries : CSKGpuBeamQueries {
    GpuBeamQueries() { cskGpuBeamQueriesInit(this); }
};
struct GpuPickDesc : CSKGpuPickDesc {
    GpuPickDesc() { cskGpuPickDescInit(this); }
};

// Where a find leaves its pairs, grown as finds need.
class GpuPairs : public Handle<CSKGpuPairs, cskRetainGpuPairs, cskReleaseGpuPairs> {
  public:
    GpuPairs() = default;
    explicit GpuPairs(Device const& d, uint32_t capacity = 0)
        : Handle(cskNewGpuPairs(d.get(), capacity)) {}

    // The last batch's, in device memory.
    PairsView view() const {
        CSKGpuPairsData d{};
        cskGpuPairsGetData(get(), &d);
        return {d.pairs, d.count};
    }
};

namespace detail {
// A C++ range function as the C ABI's: f(first, last).
template <class F> void range(void* u, uint64_t a, uint64_t b) {
    (*static_cast<F*>(u))(a, b);
}
// A map's kd walk from its data, R its record or bytes (PhotonMap::view, a GPU NONE map's).
template <class R> PhotonMapView<R> view(CSKPhotonMapData const& d) {
    return {reinterpret_cast<PhotonNode const*>(d.nodes),
            static_cast<R const*>(d.records),
            reinterpret_cast<PhotonTime const*>(d.times),
            d.count,
            {d.lo[0], d.lo[1], d.lo[2]},
            {d.hi[0], d.hi[1], d.hi[2]},
            d.policy == CSK_RADIUS_PER_QUERY};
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

    // Takes the store's deposits, but not those its blocks still buffer; on failure the map is
    // empty and the device's error set.
    template <class R> bool build(PhotonDeposits<R> const& s, Radius const& r) {
        return cskPhotonMapBuild(get(), s.get(), &r.desc);
    }
    // GPU: over the host's own arrays, which it copies.
    template <class R> bool build(PhotonArrays<R> const& a, Radius const& r) {
        CSKGpuPhotonArrays const c{sizeof(c), reinterpret_cast<CSKPhotonHeader const*>(a.nodes),
                                   a.records, reinterpret_cast<CSKPhotonTime const*>(a.times),
                                   a.count,   sizeof(R)};
        return cskPhotonMapBuildArrays(get(), &c, &r.desc);
    }
    // Photons [0, count) in as many builds as memory allows: trace(first, last) deposits a range
    // in the store, the map is built, and use(first, last) reads it (cskPhotonMapRunPasses).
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

    // GPU: a CPU map's copy (at its generation, no CUDA call), the map into a CPU one, or
    // another GPU map's copy; each waits.
    bool upload(PhotonMap const& cpu) { return cskPhotonMapUpload(get(), cpu.get()); }
    bool download(PhotonMap& cpu) const { return cskPhotonMapDownload(get(), cpu.get()); }
    bool copy_from(PhotonMap const& from) { return cskPhotonMapCopyFrom(get(), from.get()); }
    // GPU: every (query, deposit) pair csk::gather visits, in batches: use(first, last) reads
    // each batch's pairs (GpuPairs::view) in its device work.
    template <class U> bool find_pairs(GpuQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskPhotonMapFindPairs(get(), &q, p.get(), detail::range<F>,
                                     const_cast<void*>(static_cast<void const*>(&use)));
    }
    // GPU: one deposit a query, as csk::pick, crediting the guide where the desc asks; queued.
    bool pick(GpuQueries const& q, GpuPickDesc const& d, Guide const* g = nullptr) const;

    // The core's kd walk (csk::gather, csk::pick): a CPU map's, or a GPU NONE map's in device
    // memory; empty if R is not the map's record or the map has an accel.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKPhotonMapData const d = data();
        if (d.count && (!d.nodes || d.record_bytes != sizeof(R)))
            return {};
        return detail::view<R>(d);
    }
    // A pair's deposit, its record and host bits, under any accel; empty if R is not the map's
    // record.
    template <class R> Records<R> records() const {
        static_assert(detail::is_record<R>());
        static_assert(alignof(R) <= 8, "a GPU map's record needs at most 8 B alignment");
        CSKPhotonMapData const d = data();
        if (d.record_bytes != sizeof(R))
            return {};
        if (d.photons) {
            // CSKPhotonMapData's layout: the node at the record's size rounded up to 4 B
            constexpr uint32_t node = (sizeof(R) + 3) / 4 * 4, stride = node + sizeof(PhotonNode);
            auto const p = static_cast<unsigned char const*>(d.photons);
            return {p, p + node, stride, stride};
        }
        return {static_cast<unsigned char const*>(d.records),
                reinterpret_cast<unsigned char const*>(d.nodes), sizeof(R), sizeof(PhotonNode)};
    }
    // csk::optix's programs' map (IAS or GAS); empty if R is not the map's record, or with no
    // structure (NONE, PerQuery).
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

    // Unmarks every cell, between passes; on a GPU device, queued on its stream.
    bool clear() { return cskCullMaskClear(get()); }
    // Marks and tests, in the device's memory; without a mask, the default view, which keeps
    // every photon.
    CullMaskView view() const {
        CSKCullMaskData d{};
        if (!cskCullMaskGetData(get(), &d))
            return {};
        return {d.bits, d.inv_cell};
    }
};

struct GuideDesc : CSKGuideDesc {
    GuideDesc() { cskGuideDescInit(this); }
    // Pairs [CK20 4.1-4.3]: priors[e * n_casters + c] for emitter e and caster c.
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
    // Pairs without casters (CSKCaster), lights 0 to n_lights - 1 weighed by light_weights, e.g.
    // their powers. The desc points at the weights alone.
    static GuideDesc caster_free(float const* light_weights, uint32_t n_lights,
                                 uint32_t tile_res = 16) {
        GuideDesc g;
        g.kind = CSK_GUIDE_PAIRS;
        g.n_emitters = n_lights;
        g.weights = light_weights;
        g.tile_res = tile_res;
        return g;
    }
    // Lights in proportion to their powers [Jen96].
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
    // Before photon pass k >= 1.
    bool update(uint32_t k) { return cskGuideUpdate(get(), k); }
    bool reset() { return cskGuideReset(get()); }

    // A GPU guide's: from and into are CPU guides.
    bool upload(Guide const& from,
                uint32_t parts = CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK) {
        return cskGuideUpload(get(), from.get(), parts);
    }
    bool collect(Guide const& into, uint32_t channels = kBothChannels) {
        return cskGuideCollect(get(), into.get(), channels);
    }
    bool discard() { return cskGuideDiscard(get()); }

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
    // GPU: over the host's own arrays, which it copies.
    template <class R> bool build(BeamArrays<R> const& a) {
        CSKGpuBeamArrays const c{sizeof(c), reinterpret_cast<CSKBeamHeader const*>(a.headers),
                                 a.records, reinterpret_cast<CSKPhotonTime const*>(a.times),
                                 a.count,   sizeof(R)};
        return cskBeamMapBuildArrays(get(), &c);
    }
    void clear() { cskBeamMapClear(get()); }
    // As PhotonMap's.
    bool upload(BeamMap const& cpu) { return cskBeamMapUpload(get(), cpu.get()); }
    bool download(BeamMap& cpu) const { return cskBeamMapDownload(get(), cpu.get()); }
    bool copy_from(BeamMap const& from) { return cskBeamMapCopyFrom(get(), from.get()); }
    // GPU: every (query, beam) pair gather would visit, in batches as PhotonMap::find_pairs'.
    template <class U> bool find_pairs(GpuBeamQueries const& q, GpuPairs& p, U&& use) const {
        using F = std::remove_reference_t<U>;
        return cskBeamMapFindPairs(get(), &q, p.get(), detail::range<F>,
                                   const_cast<void*>(static_cast<void const*>(&use)));
    }
    // In the map's device's memory; empty if R is not the map's record.
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {
            reinterpret_cast<beam::Header const*>(d.headers), static_cast<R const*>(d.records),
            reinterpret_cast<PhotonTime const*>(d.times),     d.count,
            static_cast<beam::GpuPiece const*>(d.pieces),     detail::footprint(d.pixel_footprint)};
    }
    uint64_t handle() const { return data().handle; }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }
    // CPU: visit(i, hit, time weight) for every beam the window meets; any thread.
    template <class V> bool gather(beam::Query const& q, V&& visit) const {
        using F = std::remove_reference_t<V>;
        auto const call = [](void* u, uint32_t i, CSKBeamHit const* h, float kt) {
            (*static_cast<F*>(u))(i, *reinterpret_cast<beam::Hit const*>(h), kt);
        };
        return cskBeamMapGather(get(), reinterpret_cast<CSKBeamQuery const*>(&q), call,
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
