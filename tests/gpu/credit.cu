// test_gpu_guide.cpp's credits on the device: guide::credit, one a thread, in no set order.
#include "credit.h"

namespace {

__global__ void credit_kernel(csk::guide::FeedbackView f, Credit const* c, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        csk::guide::credit(f, c[i].channel, c[i].id, c[i].w);
}

} // namespace

void queue_credits(csk::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream) {
    credit_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(f, credits, n);
}
