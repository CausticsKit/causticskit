// test_gpu_guide.cpp's credits on the device (gpu_credit.cu).
#pragma once

#include <causticskit/guide.h>

#include <cstdint>

struct Credit {
    csk::guide::Channel channel;
    uint32_t id;
    float w;
};
// Queues guide::credit of each credit, one a thread, on `stream` (a cudaStream_t); or, if
// `cas`, gpu_credit.cu's compare-and-swap add, which stops at UINT64_MAX as guide::credit does.
void queue_credits(csk::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream, bool cas = false);
