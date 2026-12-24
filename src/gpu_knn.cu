#include <cuda_runtime_api.h>
#include <type_traits>

#include "gpu_kernels.h"
#include "knn.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// The n <= Cap smallest values pushed, kept sorted in registers [JG21 4.4.2]. The first Cap - n
// entries hold -infinity, so that every index is a constant. top() is the largest once n values
// are in, else infinity. push is FixedCandidateList::push of cudaKDTree (Apache-2.0) without its
// carried value: in a sorted list the value carried into entry j is max(e[j - 1], x).
template <uint32_t Cap> struct SortedList {
    float e[Cap];
    __device__ explicit SortedList(uint32_t n) {
#pragma unroll
        for (uint32_t j = 0; j < Cap; ++j)
            e[j] = j < Cap - n ? -kInfinity : kInfinity;
    }
    __device__ void push(float x) {
        if (!(x < e[Cap - 1]))
            return;
#pragma unroll
        for (uint32_t j = Cap - 1; j > 0; --j)
            e[j] = fmaxf(e[j - 1], fminf(x, e[j]));
        e[0] = fminf(x, e[0]);
    }
    __device__ float top() const { return e[Cap - 1]; }
    // The number of entries equal to top().
    __device__ uint32_t ties() const {
        uint32_t n = 0;
#pragma unroll
        for (uint32_t j = 0; j < Cap; ++j)
            n += e[j] == e[Cap - 1];
        return n;
    }
};

// Calls f with the least list capacity that holds n <= kKnnMost, as a compile-time constant.
template <class F> void with_cap(uint32_t n, F&& f) {
    if (n <= 17)
        f(std::integral_constant<uint32_t, 17>());
    else if (n <= 33)
        f(std::integral_constant<uint32_t, 33>());
    else
        f(std::integral_constant<uint32_t, kKnnMost>());
}

// The Knn radius stage: the N nearest distances of a photon are kept in a list of Cap.
template <uint32_t Cap>
__global__ void knn_radii_kernel(PhotonMapView<unsigned char> m, PhotonBox const* root, uint32_t N,
                                 float cap2, PhotonBall* balls) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.n || balls[i].radius < kInfinity)
        return;
    m.root = *root;
    balls[i].radius = sqrtf(knn_radius2(m, i, N, cap2, SortedList<Cap>(N)));
}

// The k-th smallest of some values, and how many of the k smallest equal it.
struct Ranked {
    float value;
    uint32_t ties;
};

// The k-th smallest of values >= 0, which is at most hi: the kNN search by counts of [Zho08 5.2],
// made exact. Counts below the edges of bins narrow the range until a list can rank what is left.
// values(bound, f) must call f with every value below bound(), the least edge known to have k
// values below it, and may call it with others.
template <class Values> __device__ Ranked kth_smallest(uint32_t k, float hi, Values&& values) {
    constexpr uint32_t kBins = 8, kLast = 16;
    float lo = 0.0f;
    uint32_t before = 0; // the number of values below lo
    do {
        float edge[kBins];
        uint32_t below[kBins];
#pragma unroll
        for (uint32_t b = 0; b < kBins; ++b) {
            edge[b] = b + 1 < kBins ? lo + (hi - lo) * (static_cast<float>(b + 1) / kBins) : hi;
            below[b] = 0;
        }
        auto const bound = [&] {
            float x = hi;
#pragma unroll
            for (uint32_t b = kBins - 1; b-- > 0;)
                x = below[b] >= k ? edge[b] : x;
            return x;
        };
        values(bound, [&](float x) {
#pragma unroll
            for (uint32_t b = 0; b < kBins; ++b)
                below[b] += x < edge[b];
        });
        if (below[kBins - 1] < k)
            return {hi, k - below[kBins - 1]};
        hi = bound();
#pragma unroll
        for (uint32_t b = 0; b < kBins; ++b)
            if (below[b] < k) {
                lo = edge[b];
                before = below[b];
            }
    } while (k - before > kLast && std::nextafter(lo, kInfinity) < hi);
    if (k - before > kLast)
        return {lo, k - before}; // the range holds one value
    SortedList<kLast> last(k - before);
    values([&] { return hi; },
           [&](float x) {
               if (x >= lo)
                   last.push(x);
           });
    return {last.top(), last.ties()};
}

// time_width of knn.h, bit for bit, by counts and a list of the time differences of the kept
// images. No source; tested faster than a list or a heap of the N neighbours.
template <uint32_t Cap>
__device__ bool time_width(PhotonMapView<unsigned char> const& m, uint32_t i, uint32_t N,
                           uint32_t kept, float cap2, float& r2, float& h) {
    // The first N neighbours met bound the distance of the N-th nearest.
    Ranked nth{0.0f, 0};
    walk_nearest(
        m, m.balls[i].pos, [&] { return nth.ties < N ? cap2 : 0.0f; },
        [&](uint32_t j, float x) {
            if (!(x < cap2) || !timed(m.balls[j]))
                return;
            nth.value = fmaxf(nth.value, x);
            ++nth.ties;
        });
    h = 1.0f;
    if (nth.ties < kept)
        return false;
    if (nth.ties >= N)
        nth = kth_smallest(N, nth.value, [&](auto&& bound, auto&& f) {
            walk_nearest(m, m.balls[i].pos, bound, [&](uint32_t j, float x) {
                if (timed(m.balls[j]))
                    f(x);
            });
        });
    auto const images = [&](auto&& f) { each_image(m, i, nth.value, nth.ties, f); };
    SortedList<Cap> nearest(kept);
    images([&](TimeImage c) { nearest.push(c.dt); });
    float const last = nearest.top();
    // Keeps the images nearer in time than the last and, of the images tied with the last in
    // time, the nearest in space.
    float farthest = 0.0f;
    uint32_t ties = 0;
    r2 = 0.0f;
    images([&](TimeImage c) {
        if (c.dt < last) {
            r2 = fmaxf(r2, c.d2);
        } else if (c.dt == last) {
            farthest = fmaxf(farthest, c.d2);
            ++ties;
        }
    });
    if (ties > nearest.ties())
        farthest = kth_smallest(nearest.ties(), farthest, [&](auto&&, auto&& f) {
                       images([&](TimeImage c) {
                           if (c.dt == last)
                               f(c.d2);
                       });
                   }).value;
    r2 = fmaxf(r2, farthest);
    h = fminf(last, 1.0f);
    return true;
}

__global__ void time_radii_kernel(PhotonTime const* times, uint32_t n, PhotonBall* balls) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        balls[i].radius = time_as_radius(times[i]);
}

template <uint32_t Cap>
__global__ void time_widths_kernel(PhotonMapView<unsigned char> m, PhotonBox const* root,
                                   PhotonTime* times, float* radii, uint32_t N, uint32_t kept,
                                   float cap2) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.n)
        return;
    m.root = *root;
    float r2;
    radii[i] = timed(m.balls[i]) && time_width<Cap>(m, i, N, kept, cap2, r2, times[i].h)
                   ? sqrtf(r2)
                   : kInfinity;
}

__global__ void radii_kernel(float const* radii, uint32_t n, PhotonBall* balls) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        balls[i].radius = radii[i];
}

} // namespace

int knn_radii(PhotonMapView<unsigned char> const& m, PhotonBox const* root, uint32_t N, float cap2,
              PhotonBall* balls, void* stream) noexcept {
    with_cap(N, [&](auto cap) {
        knn_radii_kernel<cap><<<blocks(m.n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            m, root, N, cap2, balls);
    });
    return cudaPeekAtLastError();
}

int time_radii(PhotonTime const* times, uint32_t n, PhotonBall* balls, void* stream) noexcept {
    time_radii_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(times, n, balls);
    return cudaPeekAtLastError();
}

int time_widths(PhotonMapView<unsigned char> const& m, PhotonBox const* root, uint32_t N,
                uint32_t kept, float cap2, PhotonBall* balls, PhotonTime* times, float* radii,
                void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    with_cap(kept, [&](auto cap) {
        time_widths_kernel<cap>
            <<<blocks(m.n), kBlock, 0, st>>>(m, root, times, radii, N, kept, cap2);
    });
    radii_kernel<<<blocks(m.n), kBlock, 0, st>>>(radii, m.n, balls);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END
