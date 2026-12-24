// Guide credits made in a CUDA kernel, for test_gpu_guide.cpp (gpu_credit.cu).
#pragma once

#include <causticskit/guide.h>

#include <cstdint>

CSK_NAMESPACE_USE

struct Credit {
    csk::guide::Channel channel;
    uint32_t id;
    float w;
};
// Queues one guide::credit per thread on `stream` (a cudaStream_t). With `cas`, the add is a
// compare-and-swap loop instead, which also stops at UINT64_MAX.
void queue_credits(csk::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream, bool cas = false);
