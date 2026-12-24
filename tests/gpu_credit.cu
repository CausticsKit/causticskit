// Kernels for test_gpu_guide.cpp: one guide::credit per thread, in no set order, or the same
// credit with a compare-and-swap add.
#include "gpu_credit.h"

namespace {

// guide::credit with the add written as a compare-and-swap loop that stops at UINT64_MAX. Cycles
// builds the atomics that the hardware lacks the same way (intern/cycles/util/atomic.h).
__device__ void credit_cas(csk::guide::FeedbackView const& f, Credit const& c) {
    if (c.id >= f.n)
        return;
    if (unsigned long long const q = csk::guide::quantize(c.w)) {
        auto* const p = reinterpret_cast<unsigned long long*>(
            (c.channel == csk::guide::Channel::Surface ? f.surface : f.beam) + c.id);
        unsigned long long s = *p, old;
        while ((old = atomicCAS(p, s, s + q < s ? ~0ull : s + q)) != s)
            s = old;
    }
}

template <bool kCas>
__global__ void credit_kernel(csk::guide::FeedbackView f, Credit const* c, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if constexpr (kCas)
        credit_cas(f, c[i]);
    else
        csk::guide::credit(f, c[i].channel, c[i].id, c[i].w);
}

} // namespace

void queue_credits(csk::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream, bool cas) {
    auto const k = cas ? credit_kernel<true> : credit_kernel<false>;
    k<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(f, credits, n);
}
