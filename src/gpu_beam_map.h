// The GPU beam map: a CPU beam map's arrays, or a device store's beams, on the device and the
// acceleration structure over their pieces.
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

    // After the C entry's argument checks: the other map's beams, records and times copied, at
    // its generation (held already: no CUDA call) and pixel footprint, and the receiver's own
    // pieces and structure made. A failure leaves the receiver empty; none runs on `from`'s
    // device.
    void upload(CSKBeamMapData const& cpu) { take(cpu, "cskBeamMapUpload"); }
    void download(CpuBeamMap& cpu) const;
    void copy_from(GpuBeamMap const& from) { take(from.data_, "cskBeamMapCopyFrom"); }
    void build(CSKBeamDepositsImpl* store) override;
    void build_arrays(CSKGpuBeamArrays const* a);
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
    // Copies m's arrays, in host or any device's memory (unified addressing), and builds.
    void take(CSKBeamMapData const& m, char const* what);
    // Over a's beams on the emptied map; a failure leaves it empty.
    void make(CSKGpuBeamArrays const& a, char const* what);
    void build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what);
    void piece_tree(Box const* boxes, uint32_t n, std::string const& at);

    MapDesc desc_;
    CSKPixelFootprint footprint_;
    GpuMap map_;
    DeviceMemory pieces_, tree_;
    uint32_t n_pieces_ = 0;
    CSKBeamMapData data_{};
};

} // namespace detail
CSK_NAMESPACE_END
