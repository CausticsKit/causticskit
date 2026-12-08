// A CPU guide's copy on a GPU device: its emission arrays in one allocation, and its feedback
// tables, drained as mr-sanders drains them (path_pool.cpp:1870-1877): read, then cleared.
#include "guide.h"

#include <cuda_runtime_api.h>
#include <type_traits>

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::detail::check_cuda;
using csk::detail::Gpu;

// fn(array, count) for each of the emission's arrays in d.
template <class F> void each_array(CSKGuideData& d, F const& fn) {
    auto const nu = static_cast<std::size_t>(d.table_nu), nv = static_cast<std::size_t>(d.table_nv),
               n = static_cast<std::size_t>(d.n_lights);
    fn(d.pairs, std::size_t{d.n_pairs});
    fn(d.table_func, nu * nv);
    fn(d.table_cdf, (nu + 1) * nv);
    fn(d.table_row_int, nv);
    fn(d.table_marg_cdf, nv ? nv + 1 : 0);
    fn(d.power, n);
    fn(d.power_cdf, n ? n + 1 : 0);
    fn(d.lights, n);
    fn(d.infinite, n);
}

// Each array's offset in the allocation: the largest of their elements' alignments.
constexpr std::size_t kAlign = alignof(CSKGuidePair);
static_assert(kAlign >= alignof(float) && kAlign >= alignof(uint32_t), "");

std::size_t aligned(std::size_t at) {
    return (at + kAlign - 1) / kAlign * kAlign;
}

cudaStream_t stream(Gpu const& g) {
    return static_cast<cudaStream_t>(g.desc.stream);
}

} // namespace

void CSKGpuGuideImpl::upload(CSKGuideImpl const& cpu, uint32_t parts) {
    CSKGuideData const h = cpu.data();
    bool const emission =
        (parts & CSK_GPU_GUIDE_EMISSION) && h.generation != emission_data_.generation;
    bool const feedback = (parts & CSK_GPU_GUIDE_FEEDBACK) && h.n_feedback != n_;
    if (!emission && !feedback)
        return; // critic G9: no CUDA call, so none of the stream's work is waited for
    Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    try {
        CSKGuideData d = h;
        if (emission) {
            std::size_t bytes = 0;
            each_array(d, [&](auto& p, std::size_t n) { bytes = aligned(bytes) + n * sizeof(*p); });
            if (bytes != emission_.bytes())
                emission_.allocate(device, bytes, kAlign, "a GPU guide's emission");
            auto* const base = static_cast<unsigned char*>(emission_.get());
            std::size_t at = 0;
            each_array(d, [&](auto& p, std::size_t n) {
                at = aligned(at);
                std::size_t const size = n * sizeof(*p);
                if (size)
                    check_cuda(
                        cudaMemcpyAsync(base + at, p, size, cudaMemcpyHostToDevice, stream(g)),
                        "cudaMemcpyAsync");
                p = size ? static_cast<std::remove_reference_t<decltype(p)>>(
                               static_cast<void*>(base + at))
                         : nullptr;
                at += size;
            });
            d.feedback_surface = d.feedback_beam = nullptr;
            d.n_feedback = 0;
        }
        if (feedback) {
            feedback_.reset();
            staging_.reset();
            std::size_t const cells = 2 * std::size_t{h.n_feedback};
            staging_.resize(cells, "a GPU guide's feedback, on the host");
            feedback_.allocate(device, cells * sizeof(uint64_t), alignof(uint64_t),
                               "a GPU guide's feedback");
            if (cells)
                check_cuda(cudaMemsetAsync(feedback_.get(), 0, feedback_.bytes(), stream(g)),
                           "cudaMemsetAsync");
        }
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
        if (emission)
            emission_data_ = d;
        if (feedback)
            n_ = h.n_feedback;
    } catch (...) {
        csk::detail::drain(device);
        if (emission) {
            emission_.reset();
            emission_data_ = {};
        }
        if (feedback) {
            feedback_.reset();
            staging_.reset();
            n_ = 0;
        }
        throw;
    }
}

// Each table is copied out and zeroed in stream order, so a credit queued before the call is
// added once.
void CSKGpuGuideImpl::collect(CSKGuideImpl& cpu, uint32_t channels) {
    if (!n_ || !channels)
        return;
    if (cpu.data().n_feedback != n_)
        throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                   "cskGpuGuideCollect: the guide's cells are not the tables'");
    Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    std::size_t const bytes = std::size_t{n_} * sizeof(uint64_t);
    for (uint32_t c = 0; c < 2; ++c)
        if (channels >> c & 1u) {
            void* const table = static_cast<uint64_t*>(feedback_.get()) + std::size_t{c} * n_;
            check_cuda(cudaMemcpyAsync(staging_.data() + std::size_t{c} * n_, table, bytes,
                                       cudaMemcpyDeviceToHost, stream(g)),
                       "cudaMemcpyAsync");
            check_cuda(cudaMemsetAsync(table, 0, bytes, stream(g)), "cudaMemsetAsync");
        }
    check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
    for (uint32_t c = 0; c < 2; ++c)
        if (channels >> c & 1u)
            cpu.add_feedback(static_cast<CSKChannel>(c), staging_.data() + std::size_t{c} * n_, n_);
}

void CSKGpuGuideImpl::discard() {
    if (!n_)
        return;
    Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    check_cuda(cudaMemsetAsync(feedback_.get(), 0, feedback_.bytes(), stream(g)),
               "cudaMemsetAsync");
}

CSKGuideData CSKGpuGuideImpl::data() const {
    CSKGuideData d = emission_data_;
    if (n_) {
        d.feedback_surface = static_cast<uint64_t*>(feedback_.get());
        d.feedback_beam = d.feedback_surface + n_;
        d.n_feedback = n_;
    }
    return d;
}

CSK_API_NAMESPACE_END
