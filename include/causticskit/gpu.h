// The views a host's device programs read and write through its launch params. This header
// includes no CUDA or OptiX header, so the host code that fills the params can include it too.
#pragma once

#include <causticskit/cull.h>
#include <causticskit/guide.h>
#include <causticskit/records.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

CSK_NAMESPACE_BEGIN
namespace optix {

// A photon of a GPU photon map with an IAS or GAS: the record, then the header. Interleaved
// because that tested faster on the GPU than separate arrays.
template <class R> struct Photon {
    R record;
    PhotonHeader header;
};

// A GPU photon map with an IAS or GAS, as the programs of csk::optix read it. A NONE map is
// read through a PhotonMapView instead (PhotonMap::view).
template <class R> struct Photons {
    // The layout of CSKPhotonMapData::photons: the header at the record's size rounded up to 4 B
    static_assert(sizeof(Photon<R>) == (sizeof(R) + 3) / 4 * 4 + sizeof(PhotonHeader),
                  "a GPU map's record needs at most 8 B alignment");

    Photon<R> const* photons = nullptr;
    PhotonTime const* times = nullptr; // null unless the map is timed
    uint64_t handle = 0;               // OptixTraversableHandle: an IAS or a bare GAS
    uint32_t n = 0;                    // 0: no map; a host may bind it as a bound value (below)

    CSK_HD R const& operator[](uint32_t i) const { return photons[i].record; }
    CSK_HD PhotonHeader const& header(uint32_t i) const { return photons[i].header; }
    CSK_HD uint16_t host_bits(uint32_t i) const { return photons[i].header.host_bits; }
};

} // namespace optix

// ray_visit (photon.h) for photon i of a map with an IAS or GAS, e.g. for a pair of a ray find.
template <class R, class A = AcceptAll>
CSK_HD inline RayVisit ray_visit(optix::Photons<R> const& m, uint32_t i, RayQuery const& q,
                                 Kernel k, A&& accept = {}) {
    PhotonHeader const& h = m.header(i);
    return detail::ray_visit({h.pos, h.radius}, m.times ? m.times + i : nullptr, i, q, k, accept);
}

// Where the device programs of a wave leave their deposits: slot i is for the wave's photon i.
// PhotonDeposits::compact then appends the stored slots to the store.
template <class R> struct PhotonSlots {
    PhotonHeader* headers = nullptr;
    R* records = nullptr;
    PhotonTime* times = nullptr; // null unless the store is timed
    uint8_t* stored = nullptr;   // 1 where a slot holds a deposit
    uint32_t n = 0;

    // Stores a deposit in slot i, as Block::push does in a CPU store. Without t, a timed store
    // gets the whole shutter.
    CSK_HD void store(uint32_t i, Deposit const& d, R const& r,
                      PhotonTime const* t = nullptr) const {
        PhotonHeader h;
        h.pos = d.pos;
        h.radius = d.radius;
        h.host_bits = d.host_bits;
        headers[i] = h;
        records[i] = r;
        if (times)
            times[i] = t ? *t : PhotonTime{};
        stored[i] = 1;
    }
};

// Where the device programs of a wave append their beams, in any order. Each beam has a key
// that sets its place in the store (BeamDeposits). A key made of the photon's index and the
// photon's beam count gives the order of a CPU tracer.
template <class R> struct BeamSlots {
    beam::Header* headers = nullptr;
    R* records = nullptr;
    PhotonTime* times = nullptr; // null unless the store is timed
    uint64_t* keys = nullptr;
    uint64_t* count = nullptr; // the wave's appends, which may exceed n
    uint32_t n = 0;

#if defined(__CUDACC__)
    // Appends a beam, as Block::push does in a CPU store. Without t, a timed store gets the
    // whole shutter. Returns false once the slots are full: the wave's compact then grows the
    // slots and fails, and the host appends the wave again.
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

// Deposits by index: the record and the host_bits of each. They come from a GPU photon map
// with any accel (PhotonMap::records) or from a store (records(PhotonArrays)).
template <class R> struct Records {
    unsigned char const* base = nullptr;
    unsigned char const* bits = nullptr;
    uint32_t stride = 0, bits_stride = 0;

    CSK_HD R const& operator[](uint32_t i) const {
        return *reinterpret_cast<R const*>(base + std::size_t{i} * stride);
    }
    // The bits the host gave deposit i (Deposit::host_bits).
    CSK_HD uint16_t host_bits(uint32_t i) const {
        return *reinterpret_cast<uint16_t const*>(bits + std::size_t{i} * bits_stride);
    }
};

// The pairs of a find (GpuPairs). Pair k is the index of a query and the index of a photon or
// beam in the map.
struct PairsView {
    uint32_t const* pairs = nullptr;
    uint32_t count = 0;

    CSK_HD uint32_t query(uint32_t k) const { return pairs[2 * std::size_t{k}]; }
    CSK_HD uint32_t deposit(uint32_t k) const { return pairs[2 * std::size_t{k} + 1]; }
};

// Launch params are copied as bytes. A host can bind a field as an OptiX bound value by its
// offsetof (OptixModuleCompileOptions::boundValues), e.g. Photons::n as 0 or times as null.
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
