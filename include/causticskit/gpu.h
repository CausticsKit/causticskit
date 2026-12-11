// What a host's device programs read and write through its launch params. No CUDA or OptiX
// include, so the host code that fills the params takes them too.
#pragma once

#include <causticskit/cull.h>
#include <causticskit/guide.h>
#include <causticskit/records.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

CSK_NAMESPACE_BEGIN
namespace optix {

// One photon of a GPU photon map under an IAS or GAS: its record, then its node. For a
// csk::RgbPhoton the bytes a lookup reads (flux, position, radius) lie in two 32 B sectors at
// any alignment; M3's ablation measured this interleaving faster on the GPU than the split
// (PLAN.md Q17).
template <class R> struct Photon {
    R record;
    PhotonNode node;
};

// A GPU photon map under an IAS or GAS, as csk::optix's programs read it. The kd walk reads a
// NONE map's PhotonMapView (PhotonMap::view).
template <class R> struct Photons {
    // An IAS or GAS map's CSKPhotonMapData: the node at the record's size rounded up to 4 B
    static_assert(sizeof(Photon<R>) == (sizeof(R) + 3) / 4 * 4 + sizeof(PhotonNode),
                  "a GPU map's record needs at most 8 B alignment");

    Photon<R> const* photons = nullptr;
    PhotonTime const* times = nullptr; // a timed map's
    uint64_t handle = 0;               // OptixTraversableHandle: an IAS or a bare GAS
    uint32_t n = 0;                    // 0: no map, which a host may bind (offsetof, below)

    CSK_HD R const& operator[](uint32_t i) const { return photons[i].record; }
    CSK_HD PhotonNode const& node(uint32_t i) const { return photons[i].node; }
    CSK_HD uint16_t host_bits(uint32_t i) const { return photons[i].node.host_bits; }
};

} // namespace optix

// Where a wave's device programs leave their deposits, slot i for the wave's photon i, until
// PhotonDeposits::compact.
template <class R> struct PhotonSlots {
    PhotonNode* nodes = nullptr;
    R* records = nullptr;
    PhotonTime* times = nullptr; // a timed store's
    uint8_t* stored = nullptr;   // 1 where a slot holds a deposit
    uint32_t n = 0;

    // Slot i's deposit as a CPU store's Block::push stores one: reserved fields zeroed, a timed
    // store's t or the whole shutter, then the stored flag.
    CSK_HD void store(uint32_t i, Deposit const& d, R const& r,
                      PhotonTime const* t = nullptr) const {
        PhotonNode node;
        node.pos = d.pos;
        node.radius = d.radius;
        node.host_bits = d.host_bits;
        nodes[i] = node;
        records[i] = r;
        if (times)
            times[i] = t ? *t : PhotonTime{};
        stored[i] = 1;
    }
};

// Where a wave's device programs append their beams, in any order, each with a key that places
// it in the store (BeamDeposits): the host's photon index and the photon's beam count give the CPU
// tracer's order.
template <class R> struct BeamSlots {
    beam::Header* headers = nullptr;
    R* records = nullptr;
    PhotonTime* times = nullptr; // a timed store's
    uint64_t* keys = nullptr;
    uint64_t* count = nullptr; // the wave's appends, past n too
    uint32_t n = 0;

#if defined(__CUDACC__)
    // As a CPU store's Block::push, the header as it is (csk_reserved is the build's) and a timed
    // store's time t, or the whole shutter. False past the slots: the wave's compact grows them
    // and fails, and the host appends the wave anew.
    __device__ bool append(uint64_t key, beam::Header const& b, R const& r,
                           PhotonTime const* t = nullptr) const {
        auto const i = atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ull);
        if (i >= n)
            return false;
        headers[i] = b;
        records[i] = r;
        keys[i] = key;
        if (times)
            times[i] = t ? *t : PhotonTime{};
        return true;
    }
#endif
};

// Deposits by index, each its record and its node: a GPU photon map's under any accel
// (PhotonMap::records), a NONE map's two arrays or an IAS or GAS map's photons; or a store's
// (records(PhotonArrays)).
template <class R> struct Records {
    unsigned char const* base = nullptr;
    unsigned char const* nodes = nullptr;
    uint32_t stride = 0, node_stride = 0;

    CSK_HD R const& operator[](uint32_t i) const {
        return *reinterpret_cast<R const*>(base + std::size_t{i} * stride);
    }
    // The bits the host gave deposit i (Deposit::host_bits), as PhotonMapView::host_bits.
    CSK_HD uint16_t host_bits(uint32_t i) const {
        return reinterpret_cast<PhotonNode const*>(nodes + std::size_t{i} * node_stride)->host_bits;
    }
};

// The pairs a find left (GpuPairs): pair k is a query's index and a deposit's, a photon's or
// beam's, in the map.
struct PairsView {
    uint32_t const* pairs = nullptr;
    uint32_t count = 0;

    CSK_HD uint32_t query(uint32_t k) const { return pairs[2 * std::size_t{k}]; }
    CSK_HD uint32_t deposit(uint32_t k) const { return pairs[2 * std::size_t{k} + 1]; }
};

// Launch params are copied as bytes, and a host binds a field as an OptiX bound value by its
// offsetof (OptixModuleCompileOptions::boundValues), e.g. Photons' n as 0 without surface caustics,
// times as null in an untimed render.
static_assert(std::is_standard_layout_v<optix::Photons<RgbPhoton>> &&
                  std::is_trivially_copyable_v<optix::Photons<RgbPhoton>>,
              "a launch param");
static_assert(std::is_standard_layout_v<BeamMapView<RgbBeam>> &&
                  std::is_trivially_copyable_v<BeamMapView<RgbBeam>>,
              "a launch param");
static_assert(std::is_standard_layout_v<PhotonSlots<RgbPhoton>> &&
                  std::is_trivially_copyable_v<PhotonSlots<RgbPhoton>>,
              "a launch param");
static_assert(std::is_standard_layout_v<BeamSlots<RgbBeam>> &&
                  std::is_trivially_copyable_v<BeamSlots<RgbBeam>>,
              "a launch param");
static_assert(std::is_standard_layout_v<guide::GuideView> &&
                  std::is_trivially_copyable_v<guide::GuideView>,
              "a launch param");
static_assert(std::is_standard_layout_v<guide::FeedbackView> &&
                  std::is_trivially_copyable_v<guide::FeedbackView>,
              "a launch param");
static_assert(std::is_standard_layout_v<CullMaskView> && std::is_trivially_copyable_v<CullMaskView>,
              "a launch param");
static_assert(std::is_standard_layout_v<Records<RgbPhoton>> &&
                  std::is_trivially_copyable_v<Records<RgbPhoton>>,
              "a launch param");
static_assert(std::is_standard_layout_v<PairsView> && std::is_trivially_copyable_v<PairsView>,
              "a launch param");

CSK_NAMESPACE_END
