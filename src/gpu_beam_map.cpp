#include "gpu_beam_map.h"

#include <causticskit/causticskit.hpp> // detail::footprint

#include <climits>
#include <cuda_runtime_api.h>
#include <string>

#include "beam_cut.h"
#include "gpu_beams.h"
#include "gpu_kernels.h"
#include "gpu_pairs.h"
#include "knn.h"

CSK_NAMESPACE_BEGIN
namespace detail {

GpuBeamMap::GpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc)
    : CSKBeamMapImpl(d), desc_{desc.gpu, desc.build_quality}, np_(desc.np),
      footprint_(desc.pixel_footprint) {
    // cskBeamMapFindPairs' any-hit (optix_pairs.cu)
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

void GpuBeamMap::upload(CSKBeamMapData const& m) {
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    csk::detail::Scope const scope(*device->gpu);
    clear(); // a failure leaves no generation, so the next upload copies
    char const* const what = "cskBeamMapUpload";
    csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams",
                                        m.count); // pieces >= beams
    MapDesc copy = desc_;
    copy.accel = CSK_GPU_ACCEL_NONE; // the arrays alone, then the pieces' structure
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
             m.pixel_footprint};
}

// The structure over the n beams' pieces, cut on the device (beam_cut.h) 8 widths long: the
// GAS, or under NONE the pieces' tree (piece_tree); then, with beams, waits for the stream, so
// for the build's copies too. Until it is built it holds the pieces' boxes (24 B a piece), two
// counts a beam (16 B) and CUB's scratch.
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
        check_cuda(cudaMemsetAsync(c + n, 0, sizeof(uint64_t), static_cast<cudaStream_t>(s)),
                   "cudaMemsetAsync");
        check_cuda(cut_count(map_.items.get(), n, f, kOptixPieceWidths, c, s), at.c_str());
        check_cuda(piece_offsets(scratch.get(), scratch_bytes, c, f0, n + 1, s), at.c_str());
        uint64_t total = 0;
        read_back(device, &total, f0 + n, sizeof(total));
        if (total > UINT32_MAX)
            throw Failure(CSK_ERROR_CAPACITY, w + "more than 2^32 - 1 pieces");
        if (desc_.accel == CSK_GPU_ACCEL_NONE && total > INT_MAX)
            throw Failure(CSK_ERROR_CAPACITY,
                          w + "more pieces than the kd order's sort counts (INT_MAX)");
        GpuMap::check_capacity(*device->gpu, desc_, what, "pieces", static_cast<uint32_t>(total));
        counts.reset();
        scratch.reset();
        pieces_.allocate(device, total * sizeof(csk::beam::GpuPiece), alignof(csk::beam::GpuPiece),
                         at.c_str());
        DeviceMemory boxes;
        boxes.allocate(device, total * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT,
                       (w + "boxes").c_str());
        check_cuda(cut_write(map_.items.get(), n, f, kOptixPieceWidths, f0,
                             static_cast<csk::beam::GpuPiece*>(pieces_.get()),
                             static_cast<Box*>(boxes.get()), s),
                   at.c_str());
        first.reset();
        if (desc_.accel == CSK_GPU_ACCEL_NONE)
            piece_tree(static_cast<Box const*>(boxes.get()), static_cast<uint32_t>(total), at);
        else
            map_.accel.build(device, std::move(boxes), static_cast<uint32_t>(total), desc_);
        // critic G9: only a call that copies waits
        check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(s)), "cudaStreamSynchronize");
    }
}

// A NONE map's n pieces in the kd order of their boxes' centres, and the boxes of that tree's
// ranges (beam_widths.h range_walk), 24 B a piece; meanwhile also the cut-order pieces, a 24 B
// node a piece and the kd order's scratch.
void GpuBeamMap::piece_tree(csk::detail::Box const* boxes, uint32_t n, std::string const& at) {
    using namespace csk::detail;
    auto* const s = device->gpu->desc.stream;
    n_pieces_ = n;
    std::size_t bytes = 0;
    check_cuda(kd_order_bytes(n, bytes), at.c_str());
    DeviceMemory nodes, scratch, cut = std::move(pieces_);
    nodes.allocate(device, n * sizeof(csk::PhotonNode), 16, at.c_str());
    scratch.allocate(device, bytes, 16, at.c_str());
    check_cuda(box_nodes(boxes, n, nodes.get(), s), at.c_str());
    KdOrder order;
    check_cuda(kd_order(nodes.get(), n, scratch.get(), order, s), at.c_str());
    tree_.allocate(device, n * sizeof(Bounds3f), 16, at.c_str());
    check_cuda(kd_piece_boxes(boxes, order, n, static_cast<Bounds3f*>(tree_.get()), s), at.c_str());
    pieces_.allocate(device, n * sizeof(csk::beam::GpuPiece), alignof(csk::beam::GpuPiece),
                     at.c_str());
    check_cuda(kd_rows(cut.get(), sizeof(csk::beam::GpuPiece), order, n, pieces_.get(),
                       sizeof(csk::beam::GpuPiece), s),
               at.c_str());
    check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(s)), "cudaStreamSynchronize");
}

// cskBeamMapBuild on the device: the beams copied in their order and checked, a timed pass's
// widths (widths), then the upload's boxes and structure.
void GpuBeamMap::build(CSKBeamDepositsImpl* store, float max_radius) {
    Scope const s(*device->gpu);
    clear();
    check_beam_build(*this, store, max_radius, "cskBeamMapBuild");
    auto& b = static_cast<GpuBeamDeposits&>(*store);
    make(b.arrays(), max_radius, "cskBeamMapBuild");
    b.empty();
}

void GpuBeamMap::build_arrays(CSKGpuBeamArrays const* a, float max_radius) {
    Scope const s(*device->gpu);
    clear();
    if (!a || a->size < sizeof(CSKGpuBeamArrays))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "CSKGpuBeamArrays: size too small");
    if (a->count && !(a->headers && (a->records || !a->record_bytes)))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskBeamMapBuildArrays: null arrays");
    if (!(max_radius > 0.0f))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskBeamMapBuildArrays: max_radius <= 0");
    make(*a, max_radius, "cskBeamMapBuildArrays");
}

void GpuBeamMap::find_pairs(CSKGpuBeamQueries const& q, CSKGpuPairsImpl& p, CSKRangeFunction use,
                            void* user) const {
    Scope const s(*device->gpu);
    p.find(*this, q, use, user);
}

void GpuBeamMap::make(CSKGpuBeamArrays const& a, float max_radius, char const* what) {
    std::string const w = std::string(what) + ": ";
    uint32_t const n = a.count;
    try {
        csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams", n);
        if (a.times && n > static_cast<uint32_t>(INT_MAX))
            throw csk::detail::Failure(CSK_ERROR_CAPACITY,
                                       w + "a timed pass of more beams than the kd order's sort "
                                           "counts (INT_MAX)");
        if (n) {
            auto const s = static_cast<cudaStream_t>(device->gpu->desc.stream);
            csk::detail::DeviceMemory found;
            found.allocate(device, 2 * sizeof(uint32_t), alignof(uint32_t), (w + "a flag").c_str());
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
            uint32_t seen[2]; // a refused beam, the timed
            csk::detail::read_back(device, seen, flags, sizeof(seen));
            if (seen[0])
                throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                           w + "a beam's radius or cone_slope < 0 or NaN, its box "
                                               "past 1.844e18, or a time not finite");
            found.reset();
            if (seen[1])
                widths(a.times, n, seen[1], max_radius, w);
            else if (a.times)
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
             footprint_};
}

// beam_map.cpp set_time_radii over the map's beams into its times, from `in` (n_timed of them
// timed): the beams' tree in the kd order of their midpoints, then each timed one's width. Its
// memory is freed, the work done, before the structure is built.
void GpuBeamMap::widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed, float max_radius,
                        std::string const& w) {
    using namespace csk::detail;
    auto const s = static_cast<cudaStream_t>(device->gpu->desc.stream);
    uint32_t const kept = np_ + 1, M = static_cast<uint32_t>(time_neighbours(np_, n_timed) - 1);
    std::size_t order_bytes = 0, heap_bytes = 0;
    uint32_t threads = 0;
    check_cuda(kd_order_bytes(n, order_bytes), (w + "the kd order").c_str());
    check_cuda(beam_width_heaps(n, M, kept, threads, heap_bytes), (w + "the time widths").c_str());
    DeviceMemory nodes, scratch, boxes, heaps;
    nodes.allocate(device, n * sizeof(csk::PhotonNode), 16, (w + "the beams' midpoints").c_str());
    scratch.allocate(device, order_bytes, 16, (w + "the kd order").c_str());
    boxes.allocate(device, n * sizeof(Bounds3f), 16, (w + "the beams' tree").c_str());
    heaps.allocate(device, heap_bytes, 16, (w + "the time widths' heaps").c_str());
    check_cuda(beam_nodes(map_.items.get(), n, nodes.get(), s),
               (w + "the beams' midpoints").c_str());
    KdOrder order;
    check_cuda(kd_order(nodes.get(), n, scratch.get(), order, s), (w + "the kd order").c_str());
    auto* const tree = static_cast<Bounds3f*>(boxes.get());
    check_cuda(kd_beam_boxes(map_.items.get(), order, n, tree, s), (w + "the beams' tree").c_str());
    check_cuda(beam_widths(map_.items.get(), order.index, tree, n, in, map_.times.get(), M, kept,
                           max_radius, heaps.get(), threads, s),
               (w + "the time widths").c_str());
    check_cuda(cudaStreamSynchronize(s), "cudaStreamSynchronize");
}

void GpuBeamMap::clear() noexcept {
    map_.reset();
    pieces_.reset();
    tree_.reset();
    n_pieces_ = 0;
    data_ = {};
}

} // namespace detail
CSK_NAMESPACE_END
