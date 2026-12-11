// A CPU guide's copy on a GPU device: its emission arrays in one allocation, and its feedback
// tables, drained as mr-sanders drains them (path_pool.cpp:1870-1877): read, then cleared; or,
// with its visibility, folded into its table on the device.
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

// The visibility's allocation for n cells, of doubles: 2n sums, the fold's three and its
// integral, then the fold's scratch.
std::size_t scratch_at(std::size_t n) {
    return (2 * n + 4) * sizeof(double);
}

} // namespace

void CSKGpuGuideImpl::upload(CSKGuideImpl const& cpu, uint32_t parts) {
    CSKGuideData const h = cpu.data();
    bool const emission =
        (parts & CSK_GPU_GUIDE_EMISSION) && h.generation != emission_data_.generation;
    bool const feedback = (parts & CSK_GPU_GUIDE_FEEDBACK) && h.n_feedback != n_;
    // The visibility goes with the emission it was learned for.
    bool const visibility =
        (parts & CSK_GPU_GUIDE_VISIBILITY) && h.kind == CSK_GUIDE_PAIRS &&
        (emission || (!visibility_.get() && h.generation == emission_data_.generation));
    if (!emission && !feedback && !visibility)
        return; // critic G9: no CUDA call, so none of the stream's work is waited for
    Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    try {
        if (emission && !visibility)
            visibility_.reset();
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
        if (visibility) {
            std::size_t const n = h.n_feedback, bytes = n * sizeof(double);
            csk::detail::GuideFold f{};
            f.n = h.n_feedback;
            f.nv = static_cast<uint32_t>(h.table_nv);
            check_cuda(csk::detail::guide_fold(f, 0.0f, nullptr, scratch_bytes_, stream(g)),
                       "a GPU guide's fold");
            if (visibility_.bytes() != scratch_at(n) + scratch_bytes_)
                visibility_.allocate(device, scratch_at(n) + scratch_bytes_, alignof(double),
                                     "a GPU guide's visibility");
            auto* const seen = static_cast<unsigned char*>(visibility_.get());
            for (CSKChannel c : {CSK_CHANNEL_SURFACE, CSK_CHANNEL_BEAM})
                if (n)
                    check_cuda(cudaMemcpyAsync(seen + static_cast<std::size_t>(c) * bytes,
                                               cpu.visibility(c), bytes, cudaMemcpyHostToDevice,
                                               stream(g)),
                               "cudaMemcpyAsync");
        }
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
        if (emission)
            emission_data_ = d;
        if (feedback)
            n_ = h.n_feedback;
    } catch (...) {
        csk::detail::drain(device);
        if (emission || visibility)
            visibility_.reset();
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

csk::detail::GuideFold CSKGpuGuideImpl::fold() const {
    CSKGuideData const& d = emission_data_;
    auto* const seen = static_cast<double*>(visibility_.get());
    std::size_t const n = std::size_t{d.n_pairs} * d.cells;
    auto const writable = [](float const* p) { return const_cast<float*>(p); };
    csk::detail::GuideFold f;
    f.feedback = static_cast<uint64_t*>(feedback_.get());
    f.seen = seen;
    f.sums = seen + 2 * n;
    f.func = writable(d.table_func);
    f.cdf = writable(d.table_cdf);
    f.row_int = writable(d.table_row_int);
    f.marg_cdf = writable(d.table_marg_cdf);
    f.marg_int = reinterpret_cast<float*>(f.sums + 3);
    f.pairs = reinterpret_cast<csk::guide::Pair const*>(d.pairs);
    f.n = static_cast<uint32_t>(n);
    f.cells = d.cells;
    f.nu = static_cast<uint32_t>(d.table_nu);
    f.nv = static_cast<uint32_t>(d.table_nv);
    return f;
}

// The table's integral is read back for the views, which take it by value.
void CSKGpuGuideImpl::update(uint32_t pass) {
    CSKGuideData const& d = emission_data_;
    if (emission_.get() && d.kind == CSK_GUIDE_POWER)
        return; // as cskGuideUpdate: Power learns nothing
    if (d.kind != CSK_GUIDE_PAIRS || !visibility_.get() || n_ != d.n_pairs * d.cells)
        throw csk::detail::Failure(CSK_ERROR_INVALID_OPERATION,
                                   "cskGpuGuideUpdate: no Pairs emission with its visibility, or "
                                   "no feedback tables of its cells");
    Gpu const& g = *device->gpu;
    csk::detail::Scope const s(g);
    csk::detail::GuideFold const f = fold();
    try {
        void* const scratch = static_cast<unsigned char*>(visibility_.get()) + scratch_at(f.n);
        std::size_t bytes = scratch_bytes_;
        // CSKGuideImpl::update's t [CK20 5: 1/n].
        check_cuda(csk::detail::guide_fold(f, 1.0f / static_cast<float>(uint64_t{pass} + 1),
                                           scratch, bytes, stream(g)),
                   "cskGpuGuideUpdate: the fold");
        float marg_int;
        csk::detail::read_back(device, &marg_int, f.marg_int, sizeof marg_int);
        emission_data_.table_marg_int = marg_int;
        emission_data_.generation = csk::detail::next_generation();
    } catch (...) {
        csk::detail::drain(device);
        visibility_.reset();
        emission_.reset();
        emission_data_ = {};
        throw;
    }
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
