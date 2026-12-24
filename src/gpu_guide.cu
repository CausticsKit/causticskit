// The fold of a GPU guide (cskGuideUpdate): CpuGuide::State::fold (guiding.cpp) on the device,
// with the same arithmetic per cell as on the CPU. CUB's reductions give the maxima and the sum.
#include <cub/device/device_reduce.cuh>
#include <cuda_runtime_api.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

__global__ void take_kernel(uint64_t* feedback, double* seen, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    seen[i] += static_cast<double>(feedback[i]);
    feedback[i] = 0;
}

// The visibility of a cell: the larger of its two channel values, each over its maximum [CK20 5].
struct Visibility {
    double const* seen;
    double const* sums;
    uint32_t n;

    __device__ double operator()(uint32_t i) const {
        double const ms = sums[0], mb = sums[1];
        return (max)(ms > 0.0 ? seen[i] / ms : 0.0, mb > 0.0 ? seen[n + i] / mb : 0.0);
    }
};

__global__ void blend_kernel(GuideFold f, Visibility v, float t) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.n)
        return;
    double const vsum = f.sums[2];
    float const m = static_cast<float>(v(i));
    float const u = f.pairs[i / f.cells].prior / static_cast<float>(f.cells);
    f.func[i] = vsum > 0.0 ? t * u + (1.f - t) * m / static_cast<float>(vsum) : u;
}

__global__ void rows_kernel(GuideFold f) {
    uint32_t const r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= f.nv)
        return;
    std::size_t const nu = f.nu;
    build_cdf_1d(f.func + r * nu, static_cast<int>(nu), f.cdf + r * (nu + 1), f.row_int[r]);
}

// The marginal CDF over the rows, summed in the order of build_cdf_1d: one thread per block,
// then one thread for the totals of the blocks, then one thread per value.
__global__ void marginal_blocks_kernel(GuideFold f) {
    uint32_t const lo = (blockIdx.x * blockDim.x + threadIdx.x) * uint32_t{kCdfBlock};
    if (lo >= f.nv)
        return;
    if (lo == 0)
        f.marg_cdf[0] = 0.0f;
    cdf_block(f.row_int, static_cast<int>(f.nv), f.marg_cdf, static_cast<int>(lo));
}

__global__ void marginal_totals_kernel(GuideFold f, double* __restrict__ before) {
    float const* __restrict__ const sums = f.marg_cdf; // so the loads need not wait for the stores
    double total = 0.0;
    for (uint32_t lo = 0; lo < f.nv; lo += kCdfBlock) {
        before[lo / kCdfBlock] = total;
        total += static_cast<double>(sums[(min)(lo + kCdfBlock, f.nv)]);
    }
    *f.marg_int = static_cast<float>(total);
}

__global__ void marginal_values_kernel(GuideFold f, double const* before) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > f.nv)
        return;
    f.marg_cdf[i] = cdf_value(f.marg_cdf[i], before[(i - 1) / kCdfBlock], *f.marg_int,
                              static_cast<int>(i), static_cast<int>(f.nv));
}

uint32_t cdf_blocks(uint32_t n) {
    return (n + kCdfBlock - 1) / kCdfBlock;
}

} // namespace

int guide_fold(GuideFold const& f, float t, void* scratch, std::size_t& bytes,
               void* stream) noexcept {
    auto const s = static_cast<cudaStream_t>(stream);
    auto const n = static_cast<int>(f.n);
    Visibility const vis{f.seen, f.sums, f.n};
    auto const v = thrust::make_transform_iterator(thrust::counting_iterator<uint32_t>(0), vis);
    if (!scratch) {
        std::size_t max_bytes = 0, sum_bytes = 0;
        cudaError_t e = cub::DeviceReduce::Max(nullptr, max_bytes, f.seen, f.sums, n, s);
        if (e == cudaSuccess)
            e = cub::DeviceReduce::Sum(nullptr, sum_bytes, v, f.sums + 2, n, s);
        bytes = (max)((max)(max_bytes, sum_bytes), cdf_blocks(f.nv) * sizeof(double));
        return e;
    }
    take_kernel<<<blocks(2 * uint64_t{f.n}), kBlock, 0, s>>>(f.feedback, f.seen, 2 * f.n);
    cudaError_t e = cudaPeekAtLastError();
    for (uint32_t c = 0; c < 2 && e == cudaSuccess; ++c)
        e = cub::DeviceReduce::Max(scratch, bytes, f.seen + std::size_t{c} * f.n, f.sums + c, n, s);
    if (e == cudaSuccess)
        e = cub::DeviceReduce::Sum(scratch, bytes, v, f.sums + 2, n, s);
    if (e != cudaSuccess)
        return e;
    blend_kernel<<<blocks(f.n), kBlock, 0, s>>>(f, vis, t);
    rows_kernel<<<blocks(f.nv), kBlock, 0, s>>>(f);
    // CUB is done with the scratch.
    auto* const before = static_cast<double*>(scratch);
    marginal_blocks_kernel<<<blocks(cdf_blocks(f.nv)), kBlock, 0, s>>>(f);
    marginal_totals_kernel<<<1, 1, 0, s>>>(f, before);
    marginal_values_kernel<<<blocks(f.nv), kBlock, 0, s>>>(f, before);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END
