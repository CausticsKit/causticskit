// The GPU photon map: a CPU map's deposits uploaded, or a pass's built on the device, each
// record and node interleaved (optix::Photon), and the acceleration structure over their balls
// (plan-m3 2.3-2.5); under NONE, the kd walk's, two arrays as a CPU map's (PLAN.md Q17).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include "../object.h"
#include "../photon_map.h"
#include "accel.h"
#include "deposits.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuPhotonMapImpl : csk::detail::Object {
    CSKGpuPhotonMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc);

    // cskGpuPhotonMapUpload after its argument checks; a failure leaves the map empty.
    void upload(CSKPhotonMapImpl const& cpu);
    // cskGpuPhotonMapBuild (store null) and BuildDeposits after their argument checks, on the
    // emptied map: over a's deposits, the store's taken or else a's copied; a failure leaves
    // the map empty.
    void build(CSKGpuDepositArrays const& a, CSKGpuDepositsImpl* store,
               CSKRadiusDesc const& radius);
    // Empties the map, keeping its photons' memory for the next upload or build.
    void empty() noexcept;
    void clear() noexcept;
    CSKGpuPhotonMapData data() const { return data_; }
    CSKGpuMapDesc const& desc() const { return desc_; }

  private:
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
};

CSK_API_NAMESPACE_END
