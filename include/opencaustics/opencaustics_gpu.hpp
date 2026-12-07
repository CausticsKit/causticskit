// OpenCaustics GPU runtime: header-only C++ RAII over opencaustics_gpu.h. A host that includes
// OptiX 9's headers (<optix.h>) before this one gets gpu::DeviceDesc with its function table,
// OPTIX_FUNCTION_TABLE_SYMBOL; an earlier SDK's host sets its g_optixFunctionTable itself.
#pragma once

#include <opencaustics/gpu.h>
#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
// optix_stubs.h's declaration of the table the host defines (optix_function_table_definition.h).
extern "C" OptixFunctionTable OPTIX_FUNCTION_TABLE_SYMBOL;
#define OC_GPU_DESC_NAMESPACE OPTIX_CONCATENATE_ABI_VERSION(optix_abi, OPTIX_ABI_VERSION)
#else
#define OC_GPU_DESC_NAMESPACE no_optix
#endif

OC_NAMESPACE_BEGIN
namespace gpu {

// What DeviceDesc fills depends on the headers included before this one, so each variant has a
// name of its own: translation units that differ define no entity two ways [basic.def.odr].
inline namespace OC_GPU_DESC_NAMESPACE {
struct DeviceDesc : OCGpuDeviceDesc {
    DeviceDesc() {
        ocGpuDeviceDescInit(this);
#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
        optix_function_table = &OPTIX_FUNCTION_TABLE_SYMBOL;
        optix_abi_version = OPTIX_ABI_VERSION;
#endif
    }
};
} // namespace OC_GPU_DESC_NAMESPACE

// An oc::Device for GPU objects, with a CPU parent or none.
class Device : public oc::Device {
  public:
    Device() = default;
    explicit Device(OCGpuDeviceDesc const& d) : oc::Device(ocNewGpuDevice(nullptr, &d)) {}
    Device(oc::Device const& parent, OCGpuDeviceDesc const& d)
        : oc::Device(ocNewGpuDevice(parent.get(), &d)) {}
};

struct MapDesc : OCGpuMapDesc {
    MapDesc() { ocGpuMapDescInit(this); }
};

template <class R> struct DepositArrays;
template <class R> class Deposits;

// A CPU map's copy on the device (ocGpuPhotonMapUpload), or a map built there over deposits on
// it (ocGpuPhotonMapBuild), its records typed R where it is read.
class PhotonMap : public Handle<OCGpuPhotonMap, ocRetainGpuPhotonMap, ocReleaseGpuPhotonMap> {
  public:
    PhotonMap() = default;
    explicit PhotonMap(oc::Device const& gpu, MapDesc const& desc = {})
        : Handle(ocNewGpuPhotonMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(oc::PhotonMap const& m) { return ocGpuPhotonMapUpload(get(), m.get()); }
    // Built on the device over a store's deposits, taking them, or a copy of the host's own
    // arrays, with Global or Deposited radii; it waits. No kd order, so view() is empty.
    template <class R> bool build(Deposits<R>& d, Radius const& r) {
        return ocGpuPhotonMapBuildDeposits(get(), d.get(), &r.desc);
    }
    template <class R> bool build(DepositArrays<R> const& a, Radius const& r) {
        auto const* const nodes = reinterpret_cast<OCPhotonHeader const*>(a.nodes);
        auto const* const times = reinterpret_cast<OCPhotonTime const*>(a.times);
        OCGpuDepositArrays const c{sizeof(c), nodes, a.records, times, a.count, sizeof(R)};
        return ocGpuPhotonMapBuild(get(), &c, &r.desc);
    }
    void clear() { ocGpuPhotonMapClear(get()); }
    // oc::optix's programs' map (IAS or GAS); empty if R is not the map's record, or under NONE.
    template <class R> optix::Photons<R> photons() const {
        static_assert(detail::is_record<R>());
        OCGpuPhotonMapData const d = data();
        if (d.count && (!d.photons || d.record_bytes != sizeof(R)))
            return {};
        return {static_cast<optix::Photon<R> const*>(d.photons),
                reinterpret_cast<PhotonTime const*>(d.times), d.handle, d.count};
    }
    // The core's kd walk over device memory (oc::pick, oc::gather in a kernel): an uploaded
    // NONE map's arrays; empty if R is not the map's record, or the map has an accel or no kd
    // order.
    template <class R> PhotonMapView<R> view() const {
        static_assert(detail::is_record<R>());
        OCGpuPhotonMapData const d = data();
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
    OCGpuPhotonMapData data() const {
        OCGpuPhotonMapData d{};
        ocGpuPhotonMapGetData(get(), &d);
        return d;
    }
};

// A CPU beam map's copy on the device (ocGpuBeamMapUpload), its records typed R where it is read.
class BeamMap : public Handle<OCGpuBeamMap, ocRetainGpuBeamMap, ocReleaseGpuBeamMap> {
  public:
    BeamMap() = default;
    explicit BeamMap(oc::Device const& gpu, MapDesc const& desc = {})
        : Handle(ocNewGpuBeamMap(gpu.get(), &desc)) {}

    // Waits for the copy and the build; at the GPU map's generation, makes no CUDA call.
    bool upload(oc::BeamMap const& m) { return ocGpuBeamMapUpload(get(), m.get()); }
    void clear() { ocGpuBeamMapClear(get()); }
    // Over device memory; empty if R is not the map's record.
    template <class R> BeamMapView<R> view() const {
        static_assert(detail::is_record<R>());
        OCGpuBeamMapData const d = data();
        if (d.count && d.record_bytes != sizeof(R))
            return {};
        return {reinterpret_cast<beam::Header const*>(d.headers), static_cast<R const*>(d.records),
                reinterpret_cast<PhotonTime const*>(d.times), d.count};
    }
    uint64_t handle() const { return data().handle; }
    uint32_t size() const { return data().count; }
    uint32_t generation() const { return data().generation; }

  private:
    OCGpuBeamMapData data() const {
        OCGpuBeamMapData d{};
        ocGpuBeamMapGetData(get(), &d);
        return d;
    }
};

// A CPU guide's copy on the device (ocGpuGuideUpload): views for the host's device code.
class Guide : public Handle<OCGpuGuide, ocRetainGpuGuide, ocReleaseGpuGuide> {
  public:
    static constexpr uint32_t kBothChannels = 1u << OC_CHANNEL_SURFACE | 1u << OC_CHANNEL_BEAM;

    Guide() = default;
    explicit Guide(Device const& d) : Handle(ocNewGpuGuide(d.get())) {}

    bool upload(oc::Guide const& g,
                uint32_t parts = OC_GPU_GUIDE_EMISSION | OC_GPU_GUIDE_FEEDBACK) {
        return ocGpuGuideUpload(get(), g.get(), parts);
    }
    // Device pointers, valid until the next upload.
    guide::GuideView view() const {
        OCGuideData d{};
        return ocGpuGuideGetData(get(), &d) ? detail::guide_view(d) : guide::GuideView{};
    }
    guide::FeedbackView feedback() const {
        OCGuideData d{};
        return ocGpuGuideGetData(get(), &d) ? detail::feedback_view(d) : guide::FeedbackView{};
    }
    bool collect(oc::Guide const& g, uint32_t channels = kBothChannels) {
        return ocGpuGuideCollect(get(), g.get(), channels);
    }
    bool discard() { return ocGpuGuideDiscard(get()); }
};

// A gpu::Deposits<R>'s store: count deposits in compaction order. Device pointers.
template <class R> struct DepositArrays {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed store's
    uint32_t count = 0;
};

// A wave's deposit slots of the host's record R, which its device code fills through slots(),
// and the store compact() keeps them in (ocNewGpuDeposits).
template <class R>
class Deposits : public Handle<OCGpuDeposits, ocRetainGpuDeposits, ocReleaseGpuDeposits> {
    static_assert(detail::is_record<R>());

  public:
    Deposits() = default;
    // capacity: the store's deposits; 0: slots.
    Deposits(Device const& d, uint32_t slots, bool timed = false, uint64_t capacity = 0)
        : Handle(make(d, slots, timed, capacity)) {}

    // Device pointers, for the host's launch params.
    DepositSlots<R> slots() const {
        OCGpuDepositSlots s{};
        DepositSlots<R> v;
        if (ocGpuDepositsGetSlots(get(), &s)) {
            v.nodes = reinterpret_cast<PhotonNode*>(s.nodes);
            v.records = static_cast<R*>(s.records);
            v.times = reinterpret_cast<PhotonTime*>(s.times);
            v.stored = s.stored;
            v.n = s.n;
        }
        return v;
    }
    bool compact(uint32_t count) { return ocGpuDepositsCompact(get(), count); }
    // Where the copy fails, the store is kept for a retry; where the pass refuses it, dropped.
    bool download(PhotonPass<R> const& pass, uint32_t block) {
        return ocGpuDepositsDownload(get(), pass.get(), block);
    }
    // The store; empty while it has failed.
    DepositArrays<R> arrays() const {
        OCGpuDepositArrays a{};
        ocGpuDepositsGetArrays(get(), &a);
        return {reinterpret_cast<PhotonNode const*>(a.nodes), static_cast<R const*>(a.records),
                reinterpret_cast<PhotonTime const*>(a.times), a.count};
    }
    bool clear() { return ocGpuDepositsClear(get()); }

  private:
    static OCGpuDeposits make(Device const& d, uint32_t slots, bool timed, uint64_t capacity) {
        OCGpuDepositsDesc dd;
        ocGpuDepositsDescInit(&dd);
        dd.slots = slots;
        dd.record_bytes = sizeof(R);
        dd.timed = timed;
        dd.capacity = capacity;
        return ocNewGpuDeposits(d.get(), &dd);
    }
};

} // namespace gpu
OC_NAMESPACE_END

#undef OC_GPU_DESC_NAMESPACE
