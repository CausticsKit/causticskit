// The GPU photon map: a CPU or GPU map's deposits copied, or a pass's built on the device, each
// record and node interleaved (optix::Photon), and the acceleration structure over their balls
// (plan-m3 2.3-2.5); under NONE, the kd walk's, two arrays as a CPU map's (PLAN.md Q17).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <memory>
#include <mutex>

#include "../object.h"
#include "../photon_map.h"
#include "accel.h"
#include "deposits.h"
#include "module.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGuideImpl;

struct CSKGpuPhotonMapImpl : csk::detail::Object {
    CSKGpuPhotonMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc);

    // cskGpuPhotonMapUpload, Download and CopyFrom after their argument checks. A failure
    // leaves the map copied into empty, but for a copy's on the other map's device, which
    // leaves both maps as they were.
    void upload(CSKPhotonMapImpl const& cpu);
    void download(CSKPhotonMapImpl& cpu) const;
    void copy_from(CSKGpuPhotonMapImpl const& from);
    // cskGpuPhotonMapBuild and BuildDeposits (`what`) after their argument checks, on the
    // emptied map, over a's deposits, which it copies; a failure leaves the map empty.
    void build(CSKGpuDepositArrays const& a, CSKRadiusDesc const& radius, char const* what);
    // Empties the map, keeping its photons' memory for the next upload, copy or build.
    void empty() noexcept;
    void clear() noexcept;
    // cskGpuPhotonMapPick after its argument checks, from any thread; defined in pairs.cpp.
    void pick(CSKGpuQueries const& q, CSKGpuPickDesc const& d, CSKGuideImpl const* guide) const;
    CSKGpuPhotonMapData data() const { return data_; }
    CSKGpuMapDesc const& desc() const { return desc_; }
    // Under an IAS or GAS: its GAS, and a photon's bytes.
    uint64_t gas() const { return map_.accel.gas(); }
    std::size_t pitch() const { return pitch_; }

  private:
    // A map's photons as a CPU map holds them (PLAN.md Q17): nodes with their radii (and
    // reach, for a kd walk), in kd order if `kd`, then records and times, in host or any
    // device's memory (unified addressing), and what else a CPU map keeps.
    struct Source {
        void const *nodes, *records, *times;
        uint32_t n, record_bytes;
        float lo[3], hi[3];
        CSKRadiusPolicy policy;
        uint32_t generation;
        bool kd;
    };
    // The map's Source on its device: under NONE its arrays, under an accel copies made apart
    // from its photons, which for a kd walk (`walk`) are put in kd order as build() orders
    // them, if they are in none, and given their reach; under an accel it waits for the stream.
    struct Layout {
        csk::detail::DeviceMemory nodes, records;
        Source source;
    };
    Layout layout(char const* what, bool walk) const;
    // upload's and copy_from's: copies `m` into the emptied map, then builds its structure.
    void take(Source const& m, char const* what);
    // photons_ for n photons of record_bytes; throws a Failure.
    void reserve(uint32_t n, uint32_t record_bytes, char const* what);
    // Queues the copy of n packed rows of `bytes` from device memory into each photon at
    // `offset` (record 0, node record_bytes rounded up to 4).
    void interleave(void const* from, std::size_t bytes, std::size_t offset, uint32_t n);
    // The accel over n nodes' boxes, which overwrite `nodes`, already interleaved; frees it.
    void build_accel(csk::detail::DeviceMemory nodes, uint32_t n, char const* what);

    CSKGpuMapDesc desc_;
    csk::detail::GpuMap map_; // under NONE its arrays and times; else its times and structure
    csk::detail::DeviceMemory photons_; // under an accel
    std::size_t pitch_ = 0;             // a photon's bytes
    CSKGpuPhotonMapData data_;
    CSKRadiusPolicy policy_ = CSK_RADIUS_KNN; // as CSKPhotonMapImpl's
    bool kd_ = false;                         // whether the photons are in kd order
    // The pick's OptiX pipeline, made at the first OptiX pick; the lock keeps each launch's params
    // with its launch.
    mutable std::mutex pick_mutex_;
    mutable std::unique_ptr<csk::detail::Module> pick_;
};

CSK_API_NAMESPACE_END
