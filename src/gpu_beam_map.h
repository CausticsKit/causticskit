// The GPU beam map: a CPU beam map's arrays, or a device store's beams (plan-gm GM1), on the
// device and the acceleration structure over their pieces (plan-m3 2.3-2.5, GM4).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/causticskit.h>

#include <string>

#include "beam_map.h"
#include "gpu_accel.h"
#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

struct GpuBeamMap final : CSKBeamMapImpl {
    GpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc);

    // A failure leaves the map empty.
    void upload(CSKBeamMapData const& cpu);
    void build(CSKBeamDepositsImpl* store, float max_radius) override;
    void build_arrays(CSKGpuBeamArrays const* a, float max_radius);
    void find_pairs(CSKGpuBeamQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    void clear() noexcept override;
    CSKBeamMapData data() const override { return data_; }
    MapDesc const& desc() const { return desc_; }
    // The pieces' GAS, under an IAS too; 0 with NONE or when empty.
    uint64_t gas() const { return map_.accel.gas(); }
    // The pieces; under NONE in kd order, with that tree (piece_tree) and their count (else null
    // and 0).
    csk::beam::GpuPiece const* pieces() const {
        return static_cast<csk::beam::GpuPiece const*>(pieces_.get());
    }
    Bounds3f const* tree() const { return static_cast<Bounds3f const*>(tree_.get()); }
    uint32_t n_pieces() const { return n_pieces_; }

  private:
    // Over a's beams on the emptied map; a failure leaves it empty.
    void make(CSKGpuBeamArrays const& a, float max_radius, char const* what);
    void widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed, float max_radius,
                std::string const& w);
    void build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what);
    void piece_tree(Box const* boxes, uint32_t n, std::string const& at);

    MapDesc desc_;
    uint32_t np_;
    CSKPixelFootprint footprint_;
    GpuMap map_;
    DeviceMemory pieces_, tree_;
    uint32_t n_pieces_ = 0;
    CSKBeamMapData data_{};
};

} // namespace detail
CSK_NAMESPACE_END
