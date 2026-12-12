// The GPU photon map: a CPU or GPU map's deposits copied, or a pass's built on the device, each
// record and node interleaved (optix::Photon), and the acceleration structure over their balls
// but for PerQuery, whose balls are the queries'; under NONE, the kd walk's, two arrays as a CPU
// map's.
#pragma once

#include <causticskit/causticskit.h>

#include <memory>
#include <mutex>

#include "gpu_accel.h"
#include "gpu_deposits.h"
#include "gpu_module.h"
#include "object.h"
#include "photon_map.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuPhotonMap final : CSKPhotonMapImpl {
    GpuPhotonMap(CSKDeviceImpl* d, CSKPhotonMapDesc const& desc);

    void build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) override;
    void build_arrays(CSKGpuPhotonArrays const* a, CSKRadiusDesc const* radius);
    void run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius, uint64_t count,
             CSKRangeFunction trace, CSKRangeFunction use, void* user) override;
    // After the C entry's argument checks. A failure leaves the map copied into empty, but for
    // a copy's on the other map's device, which leaves both maps as they were.
    void upload(CpuPhotonMap const& cpu);
    void download(CpuPhotonMap& cpu) const;
    void copy_from(GpuPhotonMap const& from);
    void find_pairs(CSKGpuQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    // Any thread; defined in gpu_pairs.cpp.
    void pick(CSKGpuQueries const& q, CSKGpuPickDesc const& d, CSKGuideImpl const* guide) const;
    // Empties the map, keeping its photons' memory for the next upload, copy or build.
    void empty() noexcept;
    void clear() noexcept override;
    CSKPhotonMapData data() const override {
        CSKPhotonMapData d = data_;
        d.policy = policy_;
        return d;
    }
    MapDesc const& desc() const { return desc_; }
    CSKRadiusPolicy policy() const { return policy_; }
    // Under an IAS or GAS: its GAS, and a photon's bytes.
    uint64_t gas() const { return map_.accel.gas(); }
    std::size_t pitch() const { return pitch_; }

  private:
    // A map's photons as a CPU map holds them: nodes with their radii (and reach, for a kd
    // walk), in kd order if `kd`, then records and times, in host or any device's memory
    // (unified addressing), and what else a CPU map keeps.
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
        DeviceMemory nodes, records;
        Source source;
    };
    Layout layout(char const* what, bool walk) const;
    // The device build's own refusals of n deposits, timed or not.
    void check(char const* what, uint32_t n, bool timed, CSKRadiusDesc const& r) const;
    // Over a's deposits, which it copies, on the emptied map; a failure leaves it empty.
    void make(CSKGpuPhotonArrays const& a, CSKRadiusDesc const& radius, char const* what);
    // upload's and copy_from's: copies `m` into the emptied map, then builds its structure.
    void take(Source const& m, char const* what);
    // photons_ for n photons of record_bytes; throws a Failure.
    void reserve(uint32_t n, uint32_t record_bytes, char const* what);
    // Queues the copy of n packed rows of `bytes` from device memory into each photon at
    // `offset` (record 0, node record_bytes rounded up to 4).
    void interleave(void const* from, std::size_t bytes, std::size_t offset, uint32_t n);
    // The accel over n nodes' boxes, which overwrite `nodes`, already interleaved; frees it.
    void build_accel(DeviceMemory nodes, uint32_t n, char const* what);

    MapDesc desc_;
    GpuMap map_;            // under NONE its arrays and times; else its times and structure
    DeviceMemory photons_;  // under an accel
    std::size_t pitch_ = 0; // a photon's bytes
    CSKPhotonMapData data_;
    CSKRadiusPolicy policy_ = CSK_RADIUS_KNN; // as CpuPhotonMap's
    bool kd_ = false;                         // whether the photons are in kd order
    // The pick's OptiX pipeline, made at the first OptiX pick; the lock keeps each launch's params
    // with its launch.
    mutable std::mutex pick_mutex_;
    mutable std::unique_ptr<Module> pick_;
};

} // namespace detail
CSK_NAMESPACE_END
