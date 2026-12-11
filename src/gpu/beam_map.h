// The GPU beam map: a CPU beam map's arrays, or a device store's beams (plan-gm GM1), on the
// device and the acceleration structure over their pieces (plan-m3 2.3-2.5, GM4).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/causticskit_gpu.h>

#include <string>

#include "../object.h"
#include "accel.h"
#include "kernels.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuBeamMapImpl : csk::detail::Object {
    CSKGpuBeamMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc);

    // cskGpuBeamMapUpload of the CPU map's data; a failure leaves the map empty.
    void upload(CSKBeamMapData const& cpu);
    // cskGpuBeamMapBuild, the map empty; a failure leaves it so.
    void build(CSKGpuBeamArrays const& a, float max_radius, char const* what);
    void clear() noexcept;
    CSKGpuBeamMapData data() const { return data_; }
    CSKGpuMapDesc const& desc() const { return desc_; }
    // The pieces' GAS, under an IAS too; 0 with NONE or when empty.
    uint64_t gas() const { return map_.accel.gas(); }
    // The pieces; under NONE in kd order, with that tree (piece_tree) and their count (else null
    // and 0).
    csk::beam::GpuPiece const* pieces() const {
        return static_cast<csk::beam::GpuPiece const*>(pieces_.get());
    }
    csk::detail::Bounds3f const* tree() const {
        return static_cast<csk::detail::Bounds3f const*>(tree_.get());
    }
    uint32_t n_pieces() const { return n_pieces_; }

  private:
    void widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed, float max_radius,
                std::string const& w);
    void build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what);
    void piece_tree(csk::detail::Box const* boxes, uint32_t n, std::string const& at);

    CSKGpuMapDesc desc_;
    csk::detail::GpuMap map_;
    csk::detail::DeviceMemory pieces_, tree_;
    uint32_t n_pieces_ = 0;
    CSKGpuBeamMapData data_{};
};

CSK_API_NAMESPACE_END
