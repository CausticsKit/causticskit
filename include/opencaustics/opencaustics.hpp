// OpenCaustics runtime: header-only C++ RAII over the C ABI.
#pragma once

#include <opencaustics/core.h>
#include <opencaustics/opencaustics.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

OC_NAMESPACE_BEGIN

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

struct DeviceDesc : OCDeviceDesc {
    DeviceDesc() { ocDeviceDescInit(this); }
    static DeviceDesc defaults() { return {}; }
};

class Device : public Handle<OCDevice, ocRetainDevice, ocReleaseDevice> {
  public:
    Device() = default;
    explicit Device(DeviceDesc const& d) : Handle(ocNewDevice(&d)) {}

    // The first error since the last call; clears it.
    OCError error(std::string* message = nullptr) const {
        char const* m = nullptr;
        OCError const e = ocGetDeviceError(get(), &m);
        if (message)
            *message = m ? m : "";
        return e;
    }
    bool supports(char const* feature) const { return ocDeviceSupports(get(), feature); }
    // OC_MEMORY_BUDGET_AUTO, 0 (unlimited) or bytes, for later reservations.
    bool set_memory_budget(int64_t bytes) { return ocDeviceSetMemoryBudget(get(), bytes); }
    double stat(char const* name) const {
        double v = 0.0;
        return ocDeviceGetStat(get(), name, &v) ? v : 0.0;
    }

  protected:
    explicit Device(OCDevice d) : Handle(d) {} // takes the reference (gpu::Device)
};

// The C ABI's structs are the core's types.
static_assert(sizeof(OCPhotonHeader) == sizeof(PhotonNode) &&
                  offsetof(OCPhotonHeader, host_bits) == offsetof(PhotonNode, host_bits),
              "the C ABI's node");
static_assert(sizeof(OCBeamHeader) == sizeof(beam::Header) &&
                  offsetof(OCBeamHeader, host_bits) == offsetof(beam::Header, host_bits),
              "the C ABI's beam");
static_assert(sizeof(OCPhotonTime) == sizeof(PhotonTime), "the C ABI's time");
static_assert(sizeof(OCQuery) == sizeof(Query) && offsetof(OCQuery, time) == offsetof(Query, time),
              "the C ABI's query");
static_assert(sizeof(OCGuidePair) == sizeof(guide::Pair), "the C ABI's pair");
static_assert(sizeof(OCBeamQuery) == sizeof(beam::Query) &&
                  offsetof(OCBeamQuery, time) == offsetof(beam::Query, time),
              "the C ABI's beam query");
static_assert(sizeof(OCBeamHit) == sizeof(beam::Hit), "the C ABI's beam hit");

namespace detail {

using PassHandle = Handle<OCPass, ocRetainPass, ocReleasePass>;

// Records cross the C ABI as bytes, into the library's arrays, aligned as malloc's
// (OCPassDesc); the host's __STDCPP_DEFAULT_NEW_ALIGNMENT__ follows its own flags.
template <class R> constexpr bool is_record() {
    static_assert(std::is_trivially_copyable_v<R>, "records cross the C ABI as bytes");
    static_assert(alignof(R) <= alignof(std::max_align_t),
                  "a record needs no more alignment than malloc gives (max_align_t)");
    return true;
}

// One block's deposits, buffered on the host's thread and appended in batches; it keeps
// its pass alive.
template <class H, class R> class PassBlock {
  public:
    PassBlock(PassHandle pass, uint32_t block, bool timed)
        : pass_(std::move(pass)), block_(block), timed_(timed) {}
    PassBlock(PassBlock const&) = delete;
    PassBlock& operator=(PassBlock const&) = delete;
    PassBlock(PassBlock&&) = default;
    ~PassBlock() { flush(); }

    // False once the pass has failed.
    bool flush() {
        bool const ok =
            h_.empty() ||
            ocPassAppend(pass_.get(), block_, h_.data(), r_.data(),
                         timed_ ? reinterpret_cast<OCPhotonTime const*>(t_.data()) : nullptr,
                         static_cast<uint32_t>(h_.size()));
        h_.clear();
        r_.clear();
        t_.clear();
        return ok;
    }

  protected:
    void add(H const& h, R const& r, PhotonTime t) {
        h_.push_back(h);
        r_.push_back(r);
        if (timed_)
            t_.push_back(t);
        if (h_.size() == kBatch)
            flush();
    }

  private:
    static constexpr std::size_t kBatch = 256;
    PassHandle pass_;
    uint32_t block_;
    bool timed_;
    std::vector<H> h_;
    std::vector<R> r_;
    std::vector<PhotonTime> t_;
};

inline OCPass new_pass(Device const& d, OCPassKind kind, std::size_t record_bytes, int64_t capacity,
                       bool timed) {
    OCPassDesc pd;
    ocPassDescInit(&pd);
    pd.kind = kind;
    pd.record_bytes = static_cast<uint32_t>(record_bytes);
    pd.capacity = capacity;
    pd.timed = timed;
    return ocNewPass(d.get(), &pd);
}

} // namespace detail

// A pass's deposits of the host's record R, which must be trivially copyable and need
// no more alignment than malloc gives (std::max_align_t). Blocks are filled from any
// threads, each by one thread at a time, and joined in block order. A block buffers its
// deposits and appends them when it is flushed or destroyed, so every block must be
// flushed or destroyed before the pass is built: what it still holds goes into the next
// build.
template <class R, OCPassKind Kind, class H> class Pass : public detail::PassHandle {
    static_assert(detail::is_record<R>());

  public:
    Pass() = default;
    // capacity: deposits (beams: segments); 0: derived from the memory budget (OCPassDesc).
    explicit Pass(Device const& d, int64_t capacity = 0, bool timed = false)
        : Handle(detail::new_pass(d, Kind, sizeof(R), capacity, timed)), timed_(timed) {}

    class Block : public detail::PassBlock<H, R> {
      public:
        using detail::PassBlock<H, R>::PassBlock;
        // Only the pass's own kind is taken, so a braced deposit is unambiguous.
        void push(std::conditional_t<Kind == OC_PASS_PHOTONS, Deposit, beam::Header> const& d,
                  R const& rec, PhotonTime t = {}) {
            if constexpr (Kind == OC_PASS_PHOTONS) {
                PhotonNode n;
                n.pos = d.pos;
                n.radius = d.radius;
                n.host_bits = d.host_bits;
                this->add(n, rec, t);
            } else {
                this->add(d, rec, t);
            }
        }
    };
    Block block(uint32_t b) const { return Block(*this, b, timed_); }
    int64_t count() const { return ocPassCount(get()); }
    bool failed() const { return ocPassFailed(get()); }
    int64_t capacity() const { return ocPassCapacity(get()); }

  private:
    bool timed_ = false;
};

template <class R> using PhotonPass = Pass<R, OC_PASS_PHOTONS, PhotonNode>;
template <class R> using BeamPass = Pass<R, OC_PASS_BEAMS, beam::Header>;

// A radius policy; `desc` is what crosses the C ABI.
struct Radius {
    OCRadiusDesc desc;

    Radius() { ocRadiusDescInit(&desc); }
    static Radius knn(uint32_t np = 16, float max_radius = 3.40282347e38f) {
        Radius r;
        r.desc.knn = np;
        r.desc.max_radius = max_radius;
        return r;
    }
    static Radius global(float r0, float alpha, uint32_t pass, uint32_t dims = 2) {
        Radius r;
        r.desc.policy = OC_RADIUS_GLOBAL;
        r.desc.r0 = r0;
        r.desc.alpha = alpha;
        r.desc.pass = pass;
        r.desc.dims = dims;
        return r;
    }
    static Radius per_query() {
        Radius r;
        r.desc.policy = OC_RADIUS_PER_QUERY;
        return r;
    }
    static Radius deposited() {
        Radius r;
        r.desc.policy = OC_RADIUS_DEPOSITED;
        return r;
    }
};

class PhotonMap : public Handle<OCPhotonMap, ocRetainPhotonMap, ocReleasePhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(Device const& d) : Handle(ocNewPhotonMap(d.get())) {}

    // Takes the pass's deposits, leaving it empty, but not those its blocks still buffer
    // (Pass); on failure the map is empty and the device's error set, and refused
    // arguments leave the pass as it was (ocPhotonMapBuild).
    template <class R> bool build(PhotonPass<R> const& pass, Radius const& r) {
        return ocPhotonMapBuild(get(), pass.get(), &r.desc);
    }
    // Photons [0, count) in as many builds as the device's memory allows, each over a range
    // of them in order: trace(first, last) deposits the range's photons in the pass's
    // blocks, the map is built over them, and use(first, last) reads it, e.g. view() and
    // gathers. A build out of room is retried over half its range, which the pass keeps,
    // unless r is Knn: a Knn run is one build (ocPhotonMapRunPasses). Both run on the
    // calling thread and must not throw.
    template <class R, class T, class U>
    bool run_passes(PhotonPass<R> const& pass, uint64_t count, Radius const& r, T&& trace,
                    U&& use) {
        struct F {
            T& trace;
            U& use;
        } f{trace, use};
        return ocPhotonMapRunPasses(
            get(), pass.get(), &r.desc, count,
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->trace(a, b); },
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); }, &f);
    }
    // Empty, its memory freed, at a new generation, with no pass or radius (ocPhotonMapClear).
    void clear() { ocPhotonMapClear(get()); }
    // Valid until the next build or clear; R must be the pass's record.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        OCPhotonMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        PhotonMapView<R> v{reinterpret_cast<PhotonNode const*>(d.nodes),
                           static_cast<R const*>(d.records),
                           reinterpret_cast<PhotonTime const*>(d.times), d.count};
        ocPhotonMapGetBounds(get(), &v.lo.x, &v.hi.x);
        return v;
    }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }

  private:
    OCPhotonMapData data() const {
        OCPhotonMapData d{};
        ocPhotonMapGetData(get(), &d);
        return d;
    }
};

// Photon culling (cull.h): a mask whose cells suit lookups of radius up to `radius`.
class CullMask : public Handle<OCCullMask, ocRetainCullMask, ocReleaseCullMask> {
  public:
    CullMask() = default;
    CullMask(Device const& d, float radius) : Handle(ocNewCullMask(d.get(), radius)) {}

    // Unmarks every cell, between passes.
    bool clear() { return ocCullMaskClear(get()); }
    // Marks and tests, valid while the mask lives; without a mask, the default view, which
    // keeps every photon.
    CullMaskView view() const {
        OCCullMaskData d{};
        if (!ocCullMaskGetData(get(), &d))
            return {};
        return {d.bits, d.inv_cell};
    }
};

struct GuideDesc : OCGuideDesc {
    GuideDesc() { ocGuideDescInit(this); }
    // Pairs [CK20 4.1-4.3]: priors[e * n_casters + c] for emitter e and caster c.
    static GuideDesc pairs(OCEmitter const* emitters, uint32_t n_emitters, OCCaster const* casters,
                           uint32_t n_casters, float const* priors, uint32_t tile_res = 16) {
        GuideDesc g;
        g.kind = OC_GUIDE_PAIRS;
        g.emitters = emitters;
        g.n_emitters = n_emitters;
        g.casters = casters;
        g.n_casters = n_casters;
        g.weights = priors;
        g.tile_res = tile_res;
        return g;
    }
    // Lights in proportion to their powers [Jen96].
    static GuideDesc power(OCEmitter const* emitters, uint32_t n_emitters, float const* powers) {
        GuideDesc g;
        g.kind = OC_GUIDE_POWER;
        g.emitters = emitters;
        g.n_emitters = n_emitters;
        g.weights = powers;
        return g;
    }
};

namespace detail {
// A guide's views over its data, on the host or a device (gpu::Guide).
inline guide::GuideView guide_view(OCGuideData const& d) {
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
inline guide::FeedbackView feedback_view(OCGuideData const& d) {
    return {d.feedback_surface, d.feedback_beam, d.n_feedback};
}
} // namespace detail

class Guide : public Handle<OCGuide, ocRetainGuide, ocReleaseGuide> {
  public:
    Guide() = default;
    explicit Guide(Device const& d) : Handle(ocNewGuide(d.get())) {}

    bool build(GuideDesc const& g) { return ocGuideBuild(get(), &g); }
    // Before photon pass k >= 1.
    bool update(uint32_t k) { return ocGuideUpdate(get(), k); }
    bool reset() { return ocGuideReset(get()); }
    // A device's credits (ocGuideAddFeedback) as uint64_t or CUDA's unsigned long long,
    // another type on LP64; any thread.
    template <class U, class = std::enable_if_t<std::is_unsigned_v<U> && sizeof(U) == 8>>
    bool add_feedback(guide::Channel c, U const* fixed, uint32_t n) const {
        return ocGuideAddFeedback(get(), static_cast<OCChannel>(c), fixed, n);
    }

    // Valid until the next build, update, reset or load.
    guide::GuideView view() const {
        OCGuideData d{};
        return ocGuideGetData(get(), &d) ? detail::guide_view(d) : guide::GuideView{};
    }
    guide::FeedbackView feedback() const {
        OCGuideData d{};
        return ocGuideGetData(get(), &d) ? detail::feedback_view(d) : guide::FeedbackView{};
    }
    std::vector<uint8_t> store() const {
        std::vector<uint8_t> b(ocGuideStore(get(), nullptr, 0));
        if (!b.empty() && ocGuideStore(get(), b.data(), b.size()) != b.size())
            b.clear();
        return b;
    }
    bool load(std::vector<uint8_t> const& b) { return ocGuideLoad(get(), b.data(), b.size()); }
    std::vector<float> debug_image(uint32_t& width, uint32_t& height) const {
        std::vector<float> img;
        if (!ocGuideDebugImage(get(), nullptr, &width, &height))
            return img;
        img.resize(std::size_t(width) * height);
        if (!ocGuideDebugImage(get(), img.data(), &width, &height))
            img.clear();
        return img;
    }
};

struct BeamMapDesc : OCBeamMapDesc {
    BeamMapDesc() { ocBeamMapDescInit(this); }
};

class BeamMap : public Handle<OCBeamMap, ocRetainBeamMap, ocReleaseBeamMap> {
  public:
    BeamMap() = default;
    // rtc_device: an RTCDevice whose memory monitor accounts for the library's; null for
    // the library's own, which lifts a host's Embree thread cap while the map lives
    // (OCBeamMapDesc).
    explicit BeamMap(Device const& d, void* rtc_device = nullptr, uint32_t np = 16)
        : Handle(new_map(d, rtc_device, np)) {}
    // With Embree's build quality and scene flags too: passes filled to their derived
    // capacity that failed at HIGH built at LOW (PLAN.md 7).
    explicit BeamMap(Device const& d, BeamMapDesc const& bd)
        : Handle(ocNewBeamMap(d.get(), &bd)) {}
    // A desc's address would pass for rtc_device: the desc goes by reference.
    template <class T,
              class = std::enable_if_t<std::is_convertible_v<T const*, OCBeamMapDesc const*>>>
    BeamMap(Device const&, T const*, uint32_t = 16) = delete;

    // As PhotonMap::build (ocBeamMapBuild).
    template <class R> bool build(BeamPass<R> const& pass, float max_radius) {
        return ocBeamMapBuild(get(), pass.get(), max_radius);
    }
    void clear() { ocBeamMapClear(get()); }
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        OCBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {reinterpret_cast<beam::Header const*>(d.headers), static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times), d.count};
    }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }
    // visit(i, hit, time weight) for every beam the window meets; any thread.
    template <class V> bool gather(beam::Query const& q, V&& visit) const {
        using F = std::remove_reference_t<V>;
        auto const call = [](void* u, uint32_t i, OCBeamHit const* h, float kt) {
            (*static_cast<F*>(u))(i, *reinterpret_cast<beam::Hit const*>(h), kt);
        };
        return ocBeamMapGather(get(), reinterpret_cast<OCBeamQuery const*>(&q), call,
                               const_cast<void*>(static_cast<void const*>(&visit)));
    }

  private:
    OCBeamMapData data() const {
        OCBeamMapData d{};
        ocBeamMapGetData(get(), &d);
        return d;
    }
    static OCBeamMap new_map(Device const& d, void* rtc_device, uint32_t np) {
        BeamMapDesc bd;
        bd.rtc_device = rtc_device;
        bd.np = np;
        return ocNewBeamMap(d.get(), &bd);
    }
};

OC_NAMESPACE_END
