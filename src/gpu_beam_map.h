// The GPU beam map: the arrays of a CPU beam map, or the beams of a device store, on the device,
// and the acceleration structure over the pieces of the beams.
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

    // After the C entry points' argument checks. A map already at the source's generation makes
    // no CUDA call. A failure leaves this map empty.
    void upload(CSKBeamMapData const& cpu) { take(cpu, "cskBeamMapUpload"); }
    void download(CpuBeamMap& cpu) const;
    void copy_from(GpuBeamMap const& from) { take(from.data_, "cskBeamMapCopyFrom"); }
    void build(CSKBeamDepositsImpl* store) override;
    void build_arrays(CSKGpuBeamArrays const* a);
    void find_pairs(CSKGpuBeamQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    void find_pairs(CSKGpuQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                    void* user) const;
    void clear() noexcept override;
    CSKBeamMapData data() const override { return data_; }
    MapDesc const& desc() const { return desc_; }
    // The GAS of the pieces, also when it is under an IAS, or the GAS of the unit box when the
    // pieces are instances (data().instanced). 0 with NONE or when empty.
    uint64_t gas() const { return map_.accel.gas(); }
    // The pieces, their count and their length in widths (beam_cut.h). Under NONE the pieces are
    // in the order of the tree over their boxes (box_tree).
    csk::beam::GpuPiece const* pieces() const {
        return static_cast<csk::beam::GpuPiece const*>(pieces_.get());
    }
    BoxTree tree() const { return {static_cast<PhotonNode const*>(nodes_.get()), root_}; }
    uint32_t n_pieces() const { return n_pieces_; }
    float piece_widths() const { return piece_widths_; }

  private:
    // Copies m's arrays from host memory or any device's memory (unified addressing) and builds.
    void take(CSKBeamMapData const& m, char const* what);
    // Builds over a's beams. The map is empty on entry, and a failure leaves it empty.
    void make(CSKGpuBeamArrays const& a, char const* what);
    void build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what);

    MapDesc desc_;
    CSKPixelFootprint footprint_;
    GpuMap map_;
    DeviceMemory pieces_, nodes_;
    PhotonBox root_;
    uint32_t n_pieces_ = 0;
    float piece_widths_ = 0.0f;
    bool instanced_ = false;
    CSKBeamMapData data_{};
};

// Builds the tree over n > 0 boxes into `nodes` and copies the rows `from` (`bytes` per box) to
// `rows` in the order of the tree. Waits for the stream and returns the root, or throws a Failure.
PhotonBox box_tree(CSKDeviceImpl* d, Box const* boxes, uint32_t n, void const* from,
                   DeviceMemory& rows, uint32_t bytes, DeviceMemory& nodes, std::string const& at);

} // namespace detail
CSK_NAMESPACE_END
