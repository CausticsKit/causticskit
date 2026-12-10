#include "beam_map.h"

#include <causticskit/causticskit.hpp> // detail::footprint

#include <climits>
#include <cuda_runtime_api.h>
#include <string>

#include "../beam_cut.h"
#include "../knn.h"
#include "kernels.h"

CSK_API_NAMESPACE_BEGIN

CSKGpuBeamMapImpl::CSKGpuBeamMapImpl(CSKDeviceImpl* d, CSKGpuMapDesc const& desc)
    : Object(d), desc_(desc) {
    // mr-sanders' (path_pool.cpp:919): its beam intersection programs gather and report
    // nothing (plan-m3 2.2)
    if (desc_.geometry_flags == CSK_GPU_GEOMETRY_FLAGS_DEFAULT)
        desc_.geometry_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
}

// mr-sanders AoPool::upload_beams (path_pool.cpp:903-925)
void CSKGpuBeamMapImpl::upload(CSKBeamMapData const& m) {
    if (m.generation == data_.generation)
        return; // critic G9: no CUDA call
    csk::detail::Scope const scope(*device->gpu);
    clear(); // a failure leaves no generation, so the next upload copies (:923)
    char const* const what = "cskGpuBeamMapUpload";
    csk::detail::GpuMap::check_capacity(*device->gpu, desc_, what, "beams",
                                        m.count); // pieces >= beams
    CSKGpuMapDesc copy = desc_;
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
             pieces_.get(),
             m.pixel_footprint};
}

// The structure over the n beams' pieces, cut on the device (beam_cut.h) 8 widths long, none
// under NONE; then, with beams, waits for the stream, so for the build's copies too. Until it is
// built it holds the pieces' boxes (24 B a piece), two counts a beam (16 B) and CUB's scratch.
void CSKGpuBeamMapImpl::build_pieces(uint32_t n, csk::beam::PixelFootprint const& f,
                                     char const* what) {
    using namespace csk::detail;
    auto* const s = device->gpu->desc.stream;
    if (desc_.accel != CSK_GPU_ACCEL_NONE && n) {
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
        map_.accel.build(device, std::move(boxes), static_cast<uint32_t>(total), desc_);
    }
    if (n) // critic G9: only a call that copies waits
        check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(s)), "cudaStreamSynchronize");
}

// cskBeamMapBuild on the device: the beams copied in their order and checked, a timed pass's
// widths (widths), then the upload's boxes and structure.
void CSKGpuBeamMapImpl::build(CSKGpuBeamArrays const& a, float max_radius, char const* what) {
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
            csk::detail::check_cuda(
                csk::detail::beam_check(map_.items.get(), n,
                                        csk::detail::footprint(desc_.pixel_footprint), a.times,
                                        flags, s),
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
            build_pieces(n, csk::detail::footprint(desc_.pixel_footprint), what);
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
             pieces_.get(),
             desc_.pixel_footprint};
}

// beam_map.cpp set_time_radii over the map's beams into its times, from `in` (n_timed of them
// timed): the beams' tree in the kd order of their midpoints, then each timed one's width. Its
// memory is freed, the work done, before the structure is built.
void CSKGpuBeamMapImpl::widths(CSKPhotonTime const* in, uint32_t n, uint32_t n_timed,
                               float max_radius, std::string const& w) {
    using namespace csk::detail;
    auto const s = static_cast<cudaStream_t>(device->gpu->desc.stream);
    uint32_t const kept = desc_.np + 1,
                   M = static_cast<uint32_t>(time_neighbours(desc_.np, n_timed) - 1);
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

void CSKGpuBeamMapImpl::clear() noexcept {
    map_.reset();
    pieces_.reset();
    data_ = {};
}

CSK_API_NAMESPACE_END
