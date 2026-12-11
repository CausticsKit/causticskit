// CausticsKit GPU runtime: header-only C++ RAII over causticskit_gpu.h. A host that includes
// OptiX 9's <optix_function_table.h> before this one (a host compiler's <optix.h> does; nvcc's
// has the device API only) gets gpu::DeviceDesc with its function table,
// OPTIX_FUNCTION_TABLE_SYMBOL; an earlier SDK's host sets its g_optixFunctionTable itself.
#pragma once

#include <causticskit/causticskit.hpp>
#include <causticskit/causticskit_gpu.h>
#include <causticskit/gpu.h>

#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
// optix_stubs.h's declaration of the table the host defines (optix_function_table_definition.h).
extern "C" OptixFunctionTable OPTIX_FUNCTION_TABLE_SYMBOL;
#define CSK_GPU_DESC_NAMESPACE OPTIX_CONCATENATE_ABI_VERSION(optix_abi, OPTIX_ABI_VERSION)
#else
#define CSK_GPU_DESC_NAMESPACE no_optix
#endif

CSK_NAMESPACE_BEGIN
namespace gpu {

// What DeviceDesc fills depends on the headers included before this one, so each variant has a
// name of its own: translation units that differ define no entity two ways [basic.def.odr].
inline namespace CSK_GPU_DESC_NAMESPACE {
struct DeviceDesc : CSKGpuDeviceDesc {
    DeviceDesc() {
        cskGpuDeviceDescInit(this);
#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
        optix_function_table = &OPTIX_FUNCTION_TABLE_SYMBOL;
        optix_abi_version = OPTIX_ABI_VERSION;
#endif
    }
};
} // namespace CSK_GPU_DESC_NAMESPACE

// A csk::Device for GPU objects, with a CPU parent or none.
class Device : public csk::Device {
  public:
    Device() = default;
    explicit Device(CSKGpuDeviceDesc const& d) : csk::Device(cskNewGpuDevice(nullptr, &d)) {}
    Device(csk::Device const& parent, CSKGpuDeviceDesc const& d)
        : csk::Device(cskNewGpuDevice(parent.get(), &d)) {}
};

struct MapDesc : CSKGpuMapDesc {
    MapDesc() { cskGpuMapDescInit(this); }
};

template <class R> struct DepositArrays;
template <class R> class Deposits;
class Pairs;
class Picks;
class Guide;

// The points of a find (CSKGpuQueries), filled by the host, or a store's deposits, each clipped
// at its radius (0: unclipped).
struct Queries : CSKGpuQueries {
    Queries() { cskGpuQueriesInit(this); }
    template <class R> explicit Queries(DepositArrays<R> const& a) : Queries() {
        x = a.nodes ? &a.nodes->pos.x : nullptr;
        r = a.nodes ? &a.nodes->radius : nullptr;
        x_stride = r_stride = sizeof(PhotonNode);
        count = a.count;
    }
};
// The camera windows of a beam find (CSKGpuBeamQueries), filled by the host.
struct BeamQueries : CSKGpuBeamQueries {
    BeamQueries() { cskGpuBeamQueriesInit(this); }
};
// A pick's energy and arrays (CSKGpuPickDesc), filled by the host.
struct PickDesc : CSKGpuPickDesc {
    PickDesc() { cskGpuPickDescInit(this); }
};
template <class R> struct BeamArrays;
template <class R> class Beams;

// A CPU map's or another GPU map's copy on the device (cskGpuPhotonMapUpload, CopyFrom), or a
// map built there over deposits on it (cskGpuPhotonMapBuild), its records typed R where it is
// read.
class PhotonMap : public Handle<CSKGpuPhotonMap, cskRetainGpuPhotonMap, cskReleaseGpuPhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(csk::Device const& gpu, MapDesc const& desc = {})
        : Handle(cskNewGpuPhotonMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(csk::PhotonMap const& m) { return cskGpuPhotonMapUpload(get(), m.get()); }
    // The map into a CPU map (cskGpuPhotonMapDownload), or another GPU's into this one
    // (cskGpuPhotonMapCopyFrom); each waits.
    bool download(csk::PhotonMap& m) const { return cskGpuPhotonMapDownload(get(), m.get()); }
    bool copy_from(PhotonMap const& m) { return cskGpuPhotonMapCopyFrom(get(), m.get()); }
    // Built on the device over a copy of a store's deposits, which it empties, or of the host's
    // own arrays; it waits. In kd order under NONE or with Knn radii (cskGpuPhotonMapBuild).
    template <class R> bool build(Deposits<R>& d, Radius const& r) {
        return cskGpuPhotonMapBuildDeposits(get(), d.get(), &r.desc);
    }
    template <class R> bool build(DepositArrays<R> const& a, Radius const& r) {
        auto const* const nodes = reinterpret_cast<CSKPhotonHeader const*>(a.nodes);
        auto const* const times = reinterpret_cast<CSKPhotonTime const*>(a.times);
        CSKGpuDepositArrays const c{sizeof(c), nodes, a.records, times, a.count, sizeof(R)};
        return cskGpuPhotonMapBuild(get(), &c, &r.desc);
    }
    // Photons [0, count) in as many builds as the store and the device's memory allow, as
    // csk::PhotonMap::run_passes: trace(first, last) queues the range's waves into the store's
    // slots, compacting each, the map is built over the store, and use(first, last) reads it
    // (cskGpuPhotonMapRunPasses).
    template <class R, class T, class U>
    bool run_passes(Deposits<R>& d, uint64_t count, Radius const& r, T&& trace, U&& use) {
        struct F {
            T& trace;
            U& use;
        } f{trace, use};
        return cskGpuPhotonMapRunPasses(
            get(), d.get(), &r.desc, count,
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->trace(a, b); },
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); }, &f);
    }
    // Every (query, deposit) pair csk::gather would visit, in batches of queries [first, last):
    // use(first, last) reads each batch's pairs (Pairs::view), if it has any, in its device work
    // (cskGpuPhotonMapFindPairs).
    template <class U> bool find_pairs(Queries const& q, Pairs& p, U&& use) const;
    // One deposit a query, as csk::pick, crediting the guide's feedback where the desc asks,
    // queued without waiting (cskGpuPhotonMapPick).
    bool pick(Queries const& q, PickDesc const& d, Picks& p, Guide const* g = nullptr) const;
    void clear() { cskGpuPhotonMapClear(get()); }
    // A pair's deposit, its record and host bits, under any accel; empty if R is not the map's
    // record.
    template <class R> Records<R> records() const {
        static_assert(detail::is_record<R>());
        static_assert(alignof(R) <= 8, "a GPU map's record needs at most 8 B alignment");
        CSKGpuPhotonMapData const d = data();
        if (d.record_bytes != sizeof(R))
            return {};
        if (d.photons) {
            // CSKGpuPhotonMapData's layout: the node at the record's size rounded up to 4 B
            constexpr uint32_t node = (sizeof(R) + 3) / 4 * 4, stride = node + sizeof(PhotonNode);
            auto const p = static_cast<unsigned char const*>(d.photons);
            return {p, p + node, stride, stride};
        }
        return {static_cast<unsigned char const*>(d.records),
                reinterpret_cast<unsigned char const*>(d.nodes), sizeof(R), sizeof(PhotonNode)};
    }
    // csk::optix's programs' map (IAS or GAS); empty if R is not the map's record, or under NONE.
    template <class R> optix::Photons<R> photons() const {
        static_assert(detail::is_record<R>());
        CSKGpuPhotonMapData const d = data();
        if (d.count && (!d.photons || d.record_bytes != sizeof(R)))
            return {};
        return {static_cast<optix::Photon<R> const*>(d.photons),
                reinterpret_cast<PhotonTime const*>(d.times), d.handle, d.count};
    }
    // The core's kd walk over device memory (csk::pick, csk::gather in a kernel): a NONE
    // map's arrays; empty if R is not the map's record, or the map has an accel.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKGpuPhotonMapData const d = data();
        if (d.count && (!d.nodes || d.record_bytes != sizeof(R)))
            return {};
        return {reinterpret_cast<PhotonNode const*>(d.nodes),
                static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times),
                d.count,
                {d.lo[0], d.lo[1], d.lo[2]},
                {d.hi[0], d.hi[1], d.hi[2]}};
    }
    uint64_t handle() const { return data().handle; }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }

  private:
    CSKGpuPhotonMapData data() const {
        CSKGpuPhotonMapData d{};
        cskGpuPhotonMapGetData(get(), &d);
        return d;
    }
};

// Where a find leaves its pairs (cskNewGpuPairs), grown as finds need.
class Pairs : public Handle<CSKGpuPairs, cskRetainGpuPairs, cskReleaseGpuPairs> {
  public:
    Pairs() = default;
    explicit Pairs(Device const& d, uint32_t capacity = 0)
        : Handle(cskNewGpuPairs(d.get(), capacity)) {}

    // The last batch's, in device memory.
    PairsView view() const {
        CSKGpuPairsData d{};
        cskGpuPairsGetData(get(), &d);
        return {d.pairs, d.count};
    }
};

// What a thread's picks need (cskNewGpuPicks).
class Picks : public Handle<CSKGpuPicks, cskRetainGpuPicks, cskReleaseGpuPicks> {
  public:
    Picks() = default;
    explicit Picks(Device const& d) : Handle(cskNewGpuPicks(d.get())) {}
};

template <class U> bool PhotonMap::find_pairs(Queries const& q, Pairs& p, U&& use) const {
    struct F {
        U& use;
    } f{use};
    return cskGpuPhotonMapFindPairs(
        get(), &q, p.get(), [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); },
        &f);
}

// A CPU beam map's copy on the device (cskGpuBeamMapUpload), or a map built there over beams on
// it (cskGpuBeamMapBuild), its records typed R where it is read.
class BeamMap : public Handle<CSKGpuBeamMap, cskRetainGpuBeamMap, cskReleaseGpuBeamMap> {
  public:
    BeamMap() = default;
    explicit BeamMap(csk::Device const& gpu, MapDesc const& desc = {})
        : Handle(cskNewGpuBeamMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(csk::BeamMap const& m) { return cskGpuBeamMapUpload(get(), m.get()); }
    // Built on the device over a copy of a store's beams, which it empties, or of the host's own
    // arrays; it waits.
    template <class R> bool build(Beams<R>& b, float max_radius) {
        return cskGpuBeamMapBuildBeams(get(), b.get(), max_radius);
    }
    template <class R> bool build(BeamArrays<R> const& a, float max_radius) {
        CSKGpuBeamArrays const c{sizeof(c), reinterpret_cast<CSKBeamHeader const*>(a.headers),
                                 a.records, reinterpret_cast<CSKPhotonTime const*>(a.times),
                                 a.count,   sizeof(R)};
        return cskGpuBeamMapBuild(get(), &c, max_radius);
    }
    void clear() { cskGpuBeamMapClear(get()); }
    // Every (query, beam) pair cskBeamMapGather would visit, in batches as
    // PhotonMap::find_pairs' (cskGpuBeamMapFindPairs).
    template <class U> bool find_pairs(BeamQueries const& q, Pairs& p, U&& use) const {
        struct F {
            U& use;
        } f{use};
        return cskGpuBeamMapFindPairs(
            get(), &q, p.get(),
            [](void* u, uint64_t a, uint64_t b) { static_cast<F*>(u)->use(a, b); }, &f);
    }
    // Over device memory; empty if R is not the map's record.
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKGpuBeamMapData const d = data();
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

  private:
    CSKGpuBeamMapData data() const {
        CSKGpuBeamMapData d{};
        cskGpuBeamMapGetData(get(), &d);
        return d;
    }
};

// A CPU guide's copy on the device (cskGpuGuideUpload), or one built there (cskGpuGuideBuild):
// views for the host's device code.
class Guide : public Handle<CSKGpuGuide, cskRetainGpuGuide, cskReleaseGpuGuide> {
  public:
    static constexpr uint32_t kBothChannels = 1u << CSK_CHANNEL_SURFACE | 1u << CSK_CHANNEL_BEAM;

    Guide() = default;
    explicit Guide(Device const& d) : Handle(cskNewGpuGuide(d.get())) {}

    bool upload(csk::Guide const& g,
                uint32_t parts = CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK) {
        return cskGpuGuideUpload(get(), g.get(), parts);
    }
    // Device pointers, valid until the next upload, build, update or reset.
    guide::GuideView view() const {
        CSKGuideData d{};
        return cskGpuGuideGetData(get(), &d) ? detail::guide_view(d) : guide::GuideView{};
    }
    guide::FeedbackView feedback() const {
        CSKGuideData d{};
        return cskGpuGuideGetData(get(), &d) ? detail::feedback_view(d) : guide::FeedbackView{};
    }
    bool collect(csk::Guide const& g, uint32_t channels = kBothChannels) {
        return cskGpuGuideCollect(get(), g.get(), channels);
    }
    bool discard() { return cskGpuGuideDiscard(get()); }
    bool update(uint32_t pass) { return cskGpuGuideUpdate(get(), pass); }
    bool build(GuideDesc const& g) { return cskGpuGuideBuild(get(), &g); }
    bool reset() { return cskGpuGuideReset(get()); }
};

inline bool PhotonMap::pick(Queries const& q, PickDesc const& d, Picks& p, Guide const* g) const {
    return cskGpuPhotonMapPick(get(), &q, &d, g ? g->get() : nullptr, p.get());
}

// A gpu::Deposits<R>'s store: count deposits in compaction order. Device pointers.
template <class R> struct DepositArrays {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed store's
    uint32_t count = 0;
};

// A store's deposits by index, as a map's records<R>() gives a pair's deposit: a query's
// (query(k)), as a kd-order build reorders the map's.
template <class R> Records<R> records(DepositArrays<R> const& a) {
    return {reinterpret_cast<unsigned char const*>(a.records),
            reinterpret_cast<unsigned char const*>(a.nodes), sizeof(R), sizeof(PhotonNode)};
}

// A wave's deposit slots of the host's record R, which its device code fills through slots(),
// and the store compact() keeps them in (cskNewGpuDeposits).
template <class R>
class Deposits : public Handle<CSKGpuDeposits, cskRetainGpuDeposits, cskReleaseGpuDeposits> {
    static_assert(detail::is_record<R>());

  public:
    Deposits() = default;
    // capacity: the store's deposits; 0: slots.
    Deposits(Device const& d, uint32_t slots, bool timed = false, uint64_t capacity = 0)
        : Handle(make(d, slots, timed, capacity)) {}

    // Device pointers, for the host's launch params.
    DepositSlots<R> slots() const {
        CSKGpuDepositSlots s{};
        DepositSlots<R> v;
        if (cskGpuDepositsGetSlots(get(), &s)) {
            v.nodes = reinterpret_cast<PhotonNode*>(s.nodes);
            v.records = static_cast<R*>(s.records);
            v.times = reinterpret_cast<PhotonTime*>(s.times);
            v.stored = s.stored;
            v.n = s.n;
        }
        return v;
    }
    bool compact(uint32_t count) { return cskGpuDepositsCompact(get(), count); }
    // Where the copy fails, the store is kept for a retry; where the pass refuses it, dropped.
    bool download(PhotonPass<R> const& pass, uint32_t block) {
        return cskGpuDepositsDownload(get(), pass.get(), block);
    }
    // The store; empty while it has failed.
    DepositArrays<R> arrays() const {
        CSKGpuDepositArrays a{};
        cskGpuDepositsGetArrays(get(), &a);
        return {reinterpret_cast<PhotonNode const*>(a.nodes), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
    bool clear() { return cskGpuDepositsClear(get()); }

  private:
    static CSKGpuDeposits make(Device const& d, uint32_t slots, bool timed, uint64_t capacity) {
        CSKGpuDepositsDesc dd;
        cskGpuDepositsDescInit(&dd);
        dd.slots = slots;
        dd.record_bytes = sizeof(R);
        dd.timed = timed;
        dd.capacity = capacity;
        return cskNewGpuDeposits(d.get(), &dd);
    }
};

// A gpu::Beams<R>'s store: count beams in key order. Device pointers.
template <class R> struct BeamArrays {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed store's
    uint32_t count = 0;
};

// A wave's beam slots of the host's record R, which its device code appends to through slots(),
// and the store compact() keeps them in, in key order (cskNewGpuBeams).
template <class R> class Beams : public Handle<CSKGpuBeams, cskRetainGpuBeams, cskReleaseGpuBeams> {
    static_assert(detail::is_record<R>());

  public:
    Beams() = default;
    // capacity: the store's beams at first; 0: slots.
    Beams(Device const& d, uint32_t slots, bool timed = false, uint64_t capacity = 0)
        : Handle(make(d, slots, timed, capacity)) {}

    // Device pointers, for the host's launch params; taken again after a compact that grew them.
    BeamSlots<R> slots() const {
        CSKGpuBeamSlots s{};
        if (!cskGpuBeamsGetSlots(get(), &s))
            return {};
        return {reinterpret_cast<beam::Header*>(s.headers),
                static_cast<R*>(s.records),
                reinterpret_cast<PhotonTime*>(s.times),
                s.keys,
                s.count,
                s.n};
    }
    // False with CSK_ERROR_CAPACITY where the wave outgrew its slots, which it grew: the host
    // takes slots() again and appends the wave anew; otherwise nothing changed.
    bool compact() { return cskGpuBeamsCompact(get()); }
    // Where the copy fails, the store is kept for a retry; where the pass refuses it, dropped.
    bool download(BeamPass<R> const& pass, uint32_t block) {
        return cskGpuBeamsDownload(get(), pass.get(), block);
    }
    BeamArrays<R> arrays() const {
        CSKGpuBeamArrays a{};
        cskGpuBeamsGetArrays(get(), &a);
        return {reinterpret_cast<beam::Header const*>(a.headers), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
    bool clear() { return cskGpuBeamsClear(get()); }

  private:
    static CSKGpuBeams make(Device const& d, uint32_t slots, bool timed, uint64_t capacity) {
        CSKGpuBeamsDesc bd;
        cskGpuBeamsDescInit(&bd);
        bd.slots = slots;
        bd.record_bytes = sizeof(R);
        bd.timed = timed;
        bd.capacity = capacity;
        return cskNewGpuBeams(d.get(), &bd);
    }
};

// csk::CullMask with its bits on the device: view() marks and tests in the host's device code.
class CullMask : public Handle<CSKGpuCullMask, cskRetainGpuCullMask, cskReleaseGpuCullMask> {
  public:
    CullMask() = default;
    CullMask(Device const& d, float radius) : Handle(cskNewGpuCullMask(d.get(), radius)) {}

    // Unmarks every cell, queued on the device's stream: before the pass's marks there.
    bool clear() { return cskGpuCullMaskClear(get()); }
    // Device pointers, valid while the mask lives; without a mask, the default view, which
    // keeps every photon.
    CullMaskView view() const {
        CSKCullMaskData d{};
        if (!cskGpuCullMaskGetData(get(), &d))
            return {};
        return {d.bits, d.inv_cell};
    }
};

} // namespace gpu
CSK_NAMESPACE_END

#undef CSK_GPU_DESC_NAMESPACE
