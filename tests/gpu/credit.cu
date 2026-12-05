// test_gpu_guide.cpp's credits on the device: guide::credit, one a thread, in no set order, or
// in its place plan-m5 GH10's saturating add.
#include "credit.h"

namespace {

// guide::credit with its atomicAdd a compare-and-swap loop that stops at UINT64_MAX, as Cycles
// makes an atomic the hardware lacks (intern/cycles/util/atomic.h:63-80).
__device__ void credit_saturating(oc::guide::FeedbackView const& f, Credit const& c) {
    if (c.id >= f.n)
        return;
    if (unsigned long long const q = oc::guide::quantize(c.w)) {
        auto* const p = reinterpret_cast<unsigned long long*>(
            (c.channel == oc::guide::Channel::Surface ? f.surface : f.beam) + c.id);
        unsigned long long s = *p, old;
        while ((old = atomicCAS(p, s, s + q < s ? ~0ull : s + q)) != s)
            s = old;
    }
}

template <bool kSaturating>
__global__ void credit_kernel(oc::guide::FeedbackView f, Credit const* c, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if constexpr (kSaturating)
        credit_saturating(f, c[i]);
    else
        oc::guide::credit(f, c[i].channel, c[i].id, c[i].w);
}

} // namespace

void queue_credits(oc::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream, bool saturating) {
    auto const k = saturating ? credit_kernel<true> : credit_kernel<false>;
    k<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(f, credits, n);
}
