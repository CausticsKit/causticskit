// The GPU photon map: deposits copied from a CPU or GPU map, or built from a pass on the device.
// With an accel, each record and header are interleaved (optix::Photon), under a structure over
// the balls of the deposits (none for PerQuery). Under NONE the map holds the arrays of a CPU map.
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
    // Called after the C entry point's argument checks. A failure leaves the receiving map
    // empty, except a failure of copy_from on the source map's device, which changes neither map.
    void upload(CpuPhotonMap const& cpu) { take(cpu.data(), "cskPhotonMapUpload"); }
    void download(CpuPhotonMap& cpu) const;
    void copy_from(GpuPhotonMap const& from);
    void find_pairs(CSKGpuQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    void find_pairs(CSKGpuRayQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    // May be called from any thread. Defined in gpu_pairs.cpp.
    void pick(CSKGpuQueries const& q, CSKGpuPickDesc const& d, CSKGuideImpl const* guide) const;
    // Empties the map but keeps the photons' memory for the next upload, copy or build.
    void empty() noexcept;
    void clear() noexcept override;
    CSKPhotonMapData data() const override { return data_; }
    MapDesc const& desc() const { return desc_; }
    CSKRadiusPolicy policy() const { return data_.policy; }
    // With an IAS or GAS: the GAS, and the bytes of one photon.
    uint64_t gas() const { return map_.accel.gas(); }
    std::size_t pitch() const { return pitch_; }

  private:
    // The desc of the map that arrays() builds.
    static CSKPhotonMapDesc walk_desc() {
        CSKPhotonMapDesc d;
        cskPhotonMapDescInit(&d);
        d.gpu.accel = CSK_GPU_ACCEL_NONE;
        return d;
    }
    // The data of the map in the layout of a CPU map: the arrays of the map under NONE, otherwise
    // those of `tree`, a NONE map on this device that the call builds over the photons.
    CSKPhotonMapData arrays(GpuPhotonMap& tree, char const* what) const;
    // Throws for what only the device build refuses, given n deposits that are timed or not.
    void check(char const* what, uint32_t n, bool timed, CSKRadiusDesc const& r) const;
    // Builds over copies of the deposits of `a`. The map is empty on entry and after a failure.
    void make(CSKGpuPhotonArrays const& a, CSKRadiusDesc const& radius, char const* what);
    // For upload and copy_from: empties the map, copies `m` from host memory or any device's
    // memory (unified addressing), then builds the structure.
    void take(CSKPhotonMapData const& m, char const* what);
    // Sets data_ to `m` with the arrays and structure that the map holds.
    void set(CSKPhotonMapData m);
    // Sizes photons_ for n photons with records of record_bytes. Throws a Failure.
    void reserve(uint32_t n, uint32_t record_bytes, char const* what);
    // Queues the copy of n packed rows of `bytes`, in device memory, into the photons at
    // `offset` (0 for the record; record_bytes rounded up to 4 for the header).
    void interleave(void const* from, std::size_t bytes, std::size_t offset, uint32_t n);
    // The reverse copy, from the photons to packed rows.
    void apart(void* to, std::size_t bytes, std::size_t offset, uint32_t n) const;
    // Copies the n headers into the photons and, except for PerQuery, builds the accel over
    // their boxes. The boxes overwrite `headers`, which is then freed.
    void place(DeviceMemory headers, uint32_t n, CSKRadiusPolicy policy, char const* what);

    MapDesc desc_;
    GpuMap map_;                     // under NONE: the photons, records and times;
                                     // otherwise: the times and the structure
    DeviceMemory nodes_, host_bits_; // under NONE
    DeviceMemory photons_;           // under an accel
    std::size_t pitch_ = 0;          // the bytes of one photon
    CSKPhotonMapData data_;
    // The OptiX pipeline of the pick, created at the first OptiX pick. The lock keeps the params
    // of each launch with that launch.
    mutable std::mutex pick_mutex_;
    mutable std::unique_ptr<Module> pick_;
};

} // namespace detail
CSK_NAMESPACE_END
