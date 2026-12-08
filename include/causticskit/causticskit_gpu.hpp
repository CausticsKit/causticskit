// CausticsKit GPU runtime: header-only C++ RAII over causticskit_gpu.h. A host that includes
// OptiX 9's headers (<optix.h>) before this one gets gpu::DeviceDesc with its function table,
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

// A CPU map's copy on the device (cskGpuPhotonMapUpload), or a map built there over deposits on
// it (cskGpuPhotonMapBuild), its records typed R where it is read.
class PhotonMap : public Handle<CSKGpuPhotonMap, cskRetainGpuPhotonMap, cskReleaseGpuPhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(csk::Device const& gpu, MapDesc const& desc = {})
        : Handle(cskNewGpuPhotonMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(csk::PhotonMap const& m) { return cskGpuPhotonMapUpload(get(), m.get()); }
    // Built on the device over a store's deposits, taking them, or a copy of the host's own
    // arrays, with Global or Deposited radii; it waits. No kd order, so view() is empty.
    template <class R> bool build(Deposits<R>& d, Radius const& r) {
        return cskGpuPhotonMapBuildDeposits(get(), d.get(), &r.desc);
    }
    template <class R> bool build(DepositArrays<R> const& a, Radius const& r) {
        auto const* const nodes = reinterpret_cast<CSKPhotonHeader const*>(a.nodes);
        auto const* const times = reinterpret_cast<CSKPhotonTime const*>(a.times);
        CSKGpuDepositArrays const c{sizeof(c), nodes, a.records, times, a.count, sizeof(R)};
        return cskGpuPhotonMapBuild(get(), &c, &r.desc);
    }
    void clear() { cskGpuPhotonMapClear(get()); }
    // csk::optix's programs' map (IAS or GAS); empty if R is not the map's record, or under NONE.
    template <class R> optix::Photons<R> photons() const {
        static_assert(detail::is_record<R>());
        CSKGpuPhotonMapData const d = data();
        if (d.count && (!d.photons || d.record_bytes != sizeof(R)))
            return {};
        return {static_cast<optix::Photon<R> const*>(d.photons),
                reinterpret_cast<PhotonTime const*>(d.times), d.handle, d.count};
    }
    // The core's kd walk over device memory (csk::pick, csk::gather in a kernel): an uploaded
    // NONE map's arrays; empty if R is not the map's record, or the map has an accel or no kd
    // order.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKGpuPhotonMapData const d = data();
        if (!d.kd || (d.count && (!d.nodes || d.record_bytes != sizeof(R))))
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

// A CPU beam map's copy on the device (cskGpuBeamMapUpload), its records typed R where it is read.
class BeamMap : public Handle<CSKGpuBeamMap, cskRetainGpuBeamMap, cskReleaseGpuBeamMap> {
  public:
    BeamMap() = default;
    explicit BeamMap(csk::Device const& gpu, MapDesc const& desc = {})
        : Handle(cskNewGpuBeamMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(csk::BeamMap const& m) { return cskGpuBeamMapUpload(get(), m.get()); }
    void clear() { cskGpuBeamMapClear(get()); }
    // Over device memory; empty if R is not the map's record.
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        CSKGpuBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {reinterpret_cast<beam::Header const*>(d.headers), static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times), d.count};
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

// A CPU guide's copy on the device (cskGpuGuideUpload): views for the host's device code.
class Guide : public Handle<CSKGpuGuide, cskRetainGpuGuide, cskReleaseGpuGuide> {
  public:
    static constexpr uint32_t kBothChannels = 1u << CSK_CHANNEL_SURFACE | 1u << CSK_CHANNEL_BEAM;

    Guide() = default;
    explicit Guide(Device const& d) : Handle(cskNewGpuGuide(d.get())) {}

    bool upload(csk::Guide const& g,
                uint32_t parts = CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK) {
        return cskGpuGuideUpload(get(), g.get(), parts);
    }
    // Device pointers, valid until the next upload.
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
};

// A gpu::Deposits<R>'s store: count deposits in compaction order. Device pointers.
template <class R> struct DepositArrays {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed store's
    uint32_t count = 0;
};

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
