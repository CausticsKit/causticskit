#include "gpu_beam_map.h"

#include <causticskit/causticskit.hpp> // detail::footprint

#include <cuda_runtime_api.h>
#include <string>

#include "beam_cut.h"
#include "gpu_beams.h"
#include "gpu_kernels.h"
#include "gpu_pairs.h"
#include "gpu_tree.h"

CSK_NAMESPACE_BEGIN
namespace detail {

GpuBeamMap::GpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc)
    : CSKBeamMapImpl(d), desc_{desc.gpu, desc.build_quality}, footprint_(desc.pixel_footprint) {
    // The any-hit program of cskBeamMapFindPairs (optix_pairs.cu) must run once per primitive.
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    data_.pixel_footprint = footprint_;
}

void GpuBeamMap::take(CSKBeamMapData const& m, char const* what) {
    if (m.generation == data_.generation)
        return; // no CUDA call
    csk::detail::Scope const scope(*device->gpu);
    clear(); // a failure leaves no generation, so the next upload copies
    csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams",
                                        m.count); // pieces >= beams
    MapDesc copy = desc_;
    copy.accel = CSK_GPU_ACCEL_NONE; // upload copies the arrays; build_pieces makes the structure
    map_.upload(device, copy, what, "beams", m.headers, sizeof(csk::beam::Header), m.records,
                m.record_bytes, m.times, m.count, nullptr);
    try {
        build_pieces(m.count, csk::detail::footprint(m.pixel_footprint), what);
    } catch (...) {
        csk::detail::drain(device);
        clear();
        throw;
    }
    data_ = {static_cast<CSKBeamHeader const*>(map_.items.get()),
             map_.records.get(),
             static_cast<CSKPhotonTime const*>(map_.times.get()),
             m.count,
             m.record_bytes,
             m.generation,
             map_.accel.handle(),
             desc_.accel == CSK_GPU_ACCEL_NONE ? nullptr : pieces_.get(),
             m.pixel_footprint,
             instanced_};
}

// Reads back the beams, records and times. The CPU map makes its own pieces and BVH.
void GpuBeamMap::download(CpuBeamMap& cpu) const {
#if CSK_ENABLE_BEAMS
    if (cpu.data().generation == data_.generation)
        return; // no CUDA call
    Scope const scope(*device->gpu);
    try {
        uint32_t const n = data_.count, rb = data_.record_bytes;
        CpuBeamMap::Arrays const a = cpu.receive(n, rb, data_.times != nullptr);
        if (n) {
            read_back(device, a.headers, data_.headers, n * sizeof(csk::beam::Header));
            if (rb)
                read_back(device, a.records, data_.records, std::size_t{n} * rb);
            if (data_.times)
                read_back(device, a.times, data_.times, n * sizeof(PhotonTime));
        }
        cpu.take(data_.pixel_footprint, data_.generation);
    } catch (...) {
        cpu.clear();
        throw;
    }
#else
    (void)cpu; // no CPU beam map exists without beams
#endif
}

// Cuts the n beams into pieces on the device (beam_cut.h) and builds the structure over them:
// one instance of the unit box per piece [Wal20], the GAS over the boxes of the pieces, or under
// NONE the tree over them. With n > 0 it waits for the stream, so for the caller's copies too.
// While building it also holds 24 B (box) or 80 B (instance) per piece, 16 B per beam and CUB's
// scratch.
void GpuBeamMap::build_pieces(uint32_t n, csk::beam::PixelFootprint const& f, char const* what) {
    using namespace csk::detail;
    auto* const s = device->gpu->desc.stream;
    if (n) {
        std::string const w = std::string(what) + ": ", at = w + "the pieces";
        std::size_t scratch_bytes = 0;
        check_cuda(piece_offsets(nullptr, scratch_bytes, nullptr, nullptr, n + 1, nullptr),
                   at.c_str());
        DeviceMemory counts, first, scratch;
        counts.allocate(device, (std::size_t{n} + 1) * sizeof(uint64_t), 16, at.c_str());
        first.allocate(device, (std::size_t{n} + 1) * sizeof(uint64_t), 16, at.c_str());
        scratch.allocate(device, scratch_bytes, 16, at.c_str());
        auto* const c = static_cast<uint64_t*>(counts.get());
        auto* const f0 = static_cast<uint64_t*>(first.get());
        check_cuda(cudaMemsetAsync(c + n, 0, sizeof(uint64_t), stream(*device->gpu)),
                   "cudaMemsetAsync");
        // The library's finds trace rays of mask 0xFF. A map hidden from them keeps a GAS of
        // pieces, which the finds trace directly.
        bool const ias = desc_.accel == CSK_GPU_ACCEL_IAS && (desc_.visibility_mask & 0xFFu);
        float const k = piece_widths_ = ias ? kInstancePieceWidths : kOptixPieceWidths;
        check_cuda(cut_count(map_.items.get(), n, f, k, c, s), at.c_str());
        check_cuda(piece_offsets(scratch.get(), scratch_bytes, c, f0, n + 1, s), at.c_str());
        uint64_t total = 0;
        read_back(device, &total, f0 + n, sizeof(total));
        if (total > UINT32_MAX)
            throw Failure(CSK_ERROR_CAPACITY, w + "more than 2^32 - 1 pieces");
        if (desc_.accel == CSK_GPU_ACCEL_NONE && total > kMaxItems)
            throw Failure(CSK_ERROR_CAPACITY, w + "more pieces than a tree holds (2^27)");
        n_pieces_ = static_cast<uint32_t>(total);
        instanced_ = ias && total <= device->gpu->max_instances_per_ias;
        if (!instanced_)
            GpuMap::check_capacity(*device->gpu, desc_, what, "pieces",
                                   static_cast<uint32_t>(total));
        counts.reset();
        scratch.reset();
        pieces_.allocate(device, total * sizeof(csk::beam::GpuPiece), alignof(csk::beam::GpuPiece),
                         at.c_str());
        auto* const pieces = static_cast<csk::beam::GpuPiece*>(pieces_.get());
        if (instanced_) {
            Instance proto{};
            proto.handle = map_.accel.unit_box(device, desc_);
            proto.sbt_offset = desc_.sbt_offset;
            proto.mask = desc_.visibility_mask;
            DeviceMemory instances;
            instances.allocate(device, total * sizeof(Instance), alignof(Instance),
                               (w + "instances").c_str());
            check_cuda(cut_instances(map_.items.get(), n, f, k, f0, pieces, proto,
                                     static_cast<Instance*>(instances.get()), s),
                       at.c_str());
            first.reset();
            map_.accel.instances(device, std::move(instances), static_cast<uint32_t>(total), desc_);
            return; // the IAS's build waited
        }
        DeviceMemory boxes;
        boxes.allocate(device, total * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT,
                       (w + "boxes").c_str());
        check_cuda(
            cut_write(map_.items.get(), n, f, k, f0, pieces, static_cast<Box*>(boxes.get()), s),
            at.c_str());
        first.reset();
        if (desc_.accel == CSK_GPU_ACCEL_NONE) {
            DeviceMemory const cut_order = std::move(pieces_);
            root_ = box_tree(device, static_cast<Box const*>(boxes.get()), n_pieces_,
                             cut_order.get(), pieces_, sizeof(csk::beam::GpuPiece), nodes_, at);
        } else
            map_.accel.build(device, std::move(boxes), static_cast<uint32_t>(total), desc_);
        check_cuda(cudaStreamSynchronize(stream(*device->gpu)), "cudaStreamSynchronize");
    }
}

PhotonBox box_tree(CSKDeviceImpl* d, Box const* boxes, uint32_t n, void const* from,
                   DeviceMemory& rows, uint32_t bytes, DeviceMemory& nodes, std::string const& at) {
    // One box per leaf: a piece's test costs more than a box's, and a find counts its tests
    // against BeamFind::cap. No source; tested no slower than leaves of 2 to 24.
    GpuTree tree(d, boxes, n, 1, at);
    rows.allocate(d, std::size_t{n} * bytes, 16, at.c_str());
    tree.rows(from, bytes, rows.get(), bytes);
    tree.climb(boxes);
    PhotonBox const root = tree.root();
    nodes = std::move(tree.nodes);
    return root;
}

// cskBeamMapBuild on the device: copies the beams of the store, checks the copy, then builds as an
// upload does.
void GpuBeamMap::build(CSKBeamDepositsImpl* store) {
    Scope const s(*device->gpu);
    clear();
    check_store(*this, store, "cskBeamMapBuild");
    auto& b = static_cast<GpuBeamDeposits&>(*store);
    make(b.arrays(), "cskBeamMapBuild");
    b.empty();
}

void GpuBeamMap::build_arrays(CSKGpuBeamArrays const* a) {
    Scope const s(*device->gpu);
    clear();
    if (!a || a->size < sizeof(CSKGpuBeamArrays))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "CSKGpuBeamArrays: size too small");
    if (a->count && !(a->headers && (a->records || !a->record_bytes)))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskBeamMapBuildArrays: null arrays");
    make(*a, "cskBeamMapBuildArrays");
}

void GpuBeamMap::find_pairs(CSKGpuBeamQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                            void* user) const {
    Scope const s(*device->gpu);
    p.find(*this, q, use, user);
}

void GpuBeamMap::find_pairs(CSKGpuQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                            void* user) const {
    Scope const s(*device->gpu);
    p.find(*this, q, use, user);
}

void GpuBeamMap::make(CSKGpuBeamArrays const& a, char const* what) {
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    try {
        csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams", n);
        if (n) {
            auto const s = stream(*device->gpu);
            csk::detail::DeviceMemory found;
            found.allocate(device, sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
            if (a.times)
                map_.times.allocate(device, n * sizeof(csk::PhotonTime), 16, (w + "times").c_str());
            map_.items.upload(device, a.headers, n * sizeof(csk::beam::Header),
                              (w + "beams").c_str());
            map_.records.upload(device, a.records, std::size_t{n} * a.record_bytes,
                                (w + "records").c_str());
            csk::detail::check_cuda(cudaMemsetAsync(found.get(), 0, found.bytes(), s),
                                    "cudaMemsetAsync");
            auto* const flags = static_cast<uint32_t*>(found.get());
            csk::detail::check_cuda(csk::detail::beam_check(map_.items.get(), n,
                                                            csk::detail::footprint(footprint_),
                                                            a.times, flags, s),
                                    (w + "the beams' check").c_str());
            uint32_t refused = 0;
            csk::detail::read_back(device, &refused, flags, sizeof(refused));
            if (refused)
                throw csk::detail::Failure(
                    CSK_ERROR_INVALID_ARGUMENT,
                    w + "a beam's radius or cone_slope < 0 or NaN, an end or "
                        "time not finite, or its box past 1.844e18");
            found.reset();
            if (a.times)
                csk::detail::check_cuda(cudaMemcpyAsync(map_.times.get(), a.times,
                                                        n * sizeof(csk::PhotonTime),
                                                        cudaMemcpyDeviceToDevice, s),
                                        "cudaMemcpyAsync");
            build_pieces(n, csk::detail::footprint(footprint_), what);
        }
    } catch (...) {
        csk::detail::drain(device);
        clear();
        throw;
    }
    data_ = {static_cast<CSKBeamHeader const*>(map_.items.get()),
             map_.records.get(),
             static_cast<CSKPhotonTime const*>(map_.times.get()),
             n,
             a.record_bytes,
             csk::detail::next_generation(),
             map_.accel.handle(),
             desc_.accel == CSK_GPU_ACCEL_NONE ? nullptr : pieces_.get(),
             footprint_,
             instanced_};
}

void GpuBeamMap::clear() noexcept {
    map_.reset();
    pieces_.reset();
    nodes_.reset();
    root_ = {};
    n_pieces_ = 0;
    instanced_ = false;
    data_ = {};
    data_.pixel_footprint = footprint_;
}

} // namespace detail
CSK_NAMESPACE_END
