// CausticsKit runtime: header-only C++ RAII over the C ABI.
#pragma once

#include <causticskit/causticskit.h>
#include <causticskit/core.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

class Device : public Handle<CSKDevice, cskRetainDevice, cskReleaseDevice> {
  public:
    Device() = default;
    explicit Device(DeviceDesc const& d) : Handle(cskNewDevice(&d)) {}

    // The first error since the last call; clears it.
    CSKError error(std::string* message = nullptr) const {
        char const* m = nullptr;
        CSKError const e = cskGetDeviceError(get(), &m);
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

  protected:
    explicit Device(CSKDevice d) : Handle(d) {} // takes the reference (gpu::Device)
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
static_assert(sizeof(CSKQuery) == sizeof(Query) &&
                  offsetof(CSKQuery, time) == offsetof(Query, time),
              "the C ABI's query");
static_assert(sizeof(CSKGuidePair) == sizeof(guide::Pair), "the C ABI's pair");
static_assert(sizeof(CSKBeamQuery) == sizeof(beam::Query) &&
                  offsetof(CSKBeamQuery, time) == offsetof(beam::Query, time),
              "the C ABI's beam query");
static_assert(sizeof(CSKBeamHit) == sizeof(beam::Hit), "the C ABI's beam hit");

namespace detail {

inline beam::PixelFootprint footprint(CSKPixelFootprint const& f) {
    return {{f.eye[0], f.eye[1], f.eye[2]}, f.angle};
}

using PassHandle = Handle<CSKPass, cskRetainPass, cskReleasePass>;

// Records cross the C ABI as bytes, into the library's arrays, aligned as malloc's
// (CSKPassDesc); the host's __STDCPP_DEFAULT_NEW_ALIGNMENT__ follows its own flags.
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
            cskPassAppend(pass_.get(), block_, h_.data(), r_.data(),
                          timed_ ? reinterpret_cast<CSKPhotonTime const*>(t_.data()) : nullptr,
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

inline CSKPass new_pass(Device const& d, CSKPassKind kind, std::size_t record_bytes,
                        int64_t capacity, bool timed) {
    CSKPassDesc pd;
    cskPassDescInit(&pd);
    pd.kind = kind;
    pd.record_bytes = static_cast<uint32_t>(record_bytes);
    pd.capacity = capacity;
    pd.timed = timed;
    return cskNewPass(d.get(), &pd);
}

} // namespace detail

// A pass's deposits of the host's record R, which must be trivially copyable and need
// no more alignment than malloc gives (std::max_align_t). Blocks are filled from any
// threads, each by one thread at a time, and taken in block order. A block buffers its
// deposits and appends them when it is flushed or destroyed, so every block must be
// flushed or destroyed before the pass is built: what it still holds goes into the next
// build.
template <class R, CSKPassKind Kind, class H> class Pass : public detail::PassHandle {
    static_assert(detail::is_record<R>());

  public:
    Pass() = default;
    // capacity: deposits (beams: segments); 0: derived from the memory budget (CSKPassDesc).
    explicit Pass(Device const& d, int64_t capacity = 0, bool timed = false)
        : Handle(detail::new_pass(d, Kind, sizeof(R), capacity, timed)), timed_(timed) {}

    class Block : public detail::PassBlock<H, R> {
      public:
        using detail::PassBlock<H, R>::PassBlock;
        // Only the pass's own kind is taken, so a braced deposit is unambiguous.
        void push(std::conditional_t<Kind == CSK_PASS_PHOTONS, Deposit, beam::Header> const& d,
                  R const& rec, PhotonTime t = {}) {
            if constexpr (Kind == CSK_PASS_PHOTONS) {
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
    int64_t count() const { return cskPassCount(get()); }
    bool failed() const { return cskPassFailed(get()); }
    int64_t capacity() const { return cskPassCapacity(get()); }

  private:
    bool timed_ = false;
};

template <class R> using PhotonPass = Pass<R, CSK_PASS_PHOTONS, PhotonNode>;
template <class R> using BeamPass = Pass<R, CSK_PASS_BEAMS, beam::Header>;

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

class PhotonMap : public Handle<CSKPhotonMap, cskRetainPhotonMap, cskReleasePhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(Device const& d) : Handle(cskNewPhotonMap(d.get())) {}

    // Takes the pass's deposits, leaving it empty, but not those its blocks still buffer
    // (Pass); on failure the map is empty and the device's error set, and refused
    // arguments leave the pass as it was (cskPhotonMapBuild). With `gpu`, the same map, its
    // Knn radii found on that GPU device where it takes them (cskPhotonMapBuildWith).
    template <class R>
    bool build(PhotonPass<R> const& pass, Radius const& r, Device const& gpu = {}) {
        return cskPhotonMapBuildWith(get(), pass.get(), &r.desc, gpu.get());
    }
    // Photons [0, count) in as many builds as the device's memory allows, each over a range
    // of them in order: trace(first, last) deposits the range's photons in the pass's
    // blocks, the map is built over them, and use(first, last) reads it, e.g. view() and
    // gathers. A build out of room is retried over half its range, which the pass keeps,
    // unless r is Knn: a Knn run is one build (cskPhotonMapRunPasses). Both run on the
    // calling thread and must not throw.
    template <class R, class T, class U>
    bool run_passes(PhotonPass<R> const& pass, uint64_t count, Radius const& r, T&& trace,
                    U&& use) {
        struct F {
            T& trace;
            U& use;
        } f{trace, use};
        return cskPhotonMapRunPasses(
            get(), pass.get(), &r.desc, count,
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->trace(a, b); },
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); }, &f);
    }
    // Empty, its memory freed, at a new generation, with no pass or radius (cskPhotonMapClear).
    void clear() { cskPhotonMapClear(get()); }
    // Valid until the next build or clear; R must be the pass's record.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKPhotonMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        PhotonMapView<R> v{reinterpret_cast<PhotonNode const*>(d.nodes),
                           static_cast<R const*>(d.records),
                           reinterpret_cast<PhotonTime const*>(d.times), d.count};
        cskPhotonMapGetBounds(get(), &v.lo.x, &v.hi.x);
        return v;
    }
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
    // A device's credits (cskGuideAddFeedback) as uint64_t or CUDA's unsigned long long,
    // another type on LP64; any thread.
    template <class U, class = std::enable_if_t<std::is_unsigned_v<U> && sizeof(U) == 8>>
    bool add_feedback(guide::Channel c, U const* fixed, uint32_t n) const {
        return cskGuideAddFeedback(get(), static_cast<CSKChannel>(c), fixed, n);
    }

    // A GPU guide's: from and into are CPU guides.
    bool upload(Guide const& from,
                uint32_t parts = CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK) {
        return cskGuideUpload(get(), from.get(), parts);
    }
    bool collect(Guide const& into, uint32_t channels = kBothChannels) {
        return cskGuideCollect(get(), into.get(), channels);
    }
    bool discard() { return cskGuideDiscard(get()); }

    // In the device's memory, valid until the next build, update, reset, load or upload.
    guide::GuideView view() const {
        CSKGuideData d{};
        return cskGuideGetData(get(), &d) ? detail::guide_view(d) : guide::GuideView{};
    }
    guide::FeedbackView feedback() const {
        CSKGuideData d{};
        return cskGuideGetData(get(), &d) ? detail::feedback_view(d) : guide::FeedbackView{};
    }
    std::vector<uint8_t> store() const {
        std::vector<uint8_t> b(cskGuideStore(get(), nullptr, 0));
        if (!b.empty() && cskGuideStore(get(), b.data(), b.size()) != b.size())
            b.clear();
        return b;
    }
    bool load(std::vector<uint8_t> const& b) { return cskGuideLoad(get(), b.data(), b.size()); }
    std::vector<float> debug_image(uint32_t& width, uint32_t& height) const {
        std::vector<float> img;
        if (!cskGuideDebugImage(get(), nullptr, &width, &height))
            return img;
        img.resize(std::size_t(width) * height);
        if (!cskGuideDebugImage(get(), img.data(), &width, &height))
            img.clear();
        return img;
    }
};

struct BeamMapDesc : CSKBeamMapDesc {
    BeamMapDesc() { cskBeamMapDescInit(this); }
};

class BeamMap : public Handle<CSKBeamMap, cskRetainBeamMap, cskReleaseBeamMap> {
  public:
    BeamMap() = default;
    // rtc_device: an RTCDevice whose memory monitor accounts for the library's; null for
    // the library's own, which lifts a host's Embree thread cap while the map lives
    // (CSKBeamMapDesc).
    explicit BeamMap(Device const& d, void* rtc_device = nullptr, uint32_t np = 16)
        : Handle(new_map(d, rtc_device, np)) {}
    // With Embree's build quality and scene flags too (CSKBeamMapDesc).
    explicit BeamMap(Device const& d, BeamMapDesc const& bd)
        : Handle(cskNewBeamMap(d.get(), &bd)) {}
    // A desc's address would pass for rtc_device: the desc goes by reference.
    template <class T,
              class = std::enable_if_t<std::is_convertible_v<T const*, CSKBeamMapDesc const*>>>
    BeamMap(Device const&, T const*, uint32_t = 16) = delete;

    // As PhotonMap::build (cskBeamMapBuild).
    template <class R> bool build(BeamPass<R> const& pass, float max_radius) {
        return cskBeamMapBuild(get(), pass.get(), max_radius);
    }
    void clear() { cskBeamMapClear(get()); }
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {reinterpret_cast<beam::Header const*>(d.headers),
                static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times),
                d.count,
                nullptr,
                detail::footprint(d.pixel_footprint)};
    }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }
    // visit(i, hit, time weight) for every beam the window meets; any thread.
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
    static CSKBeamMap new_map(Device const& d, void* rtc_device, uint32_t np) {
        BeamMapDesc bd;
        bd.rtc_device = rtc_device;
        bd.np = np;
        return cskNewBeamMap(d.get(), &bd);
    }
};

CSK_NAMESPACE_END
