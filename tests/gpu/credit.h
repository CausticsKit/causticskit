// test_gpu_guide.cpp's credits on the device (credit.cu).
#pragma once

#include <opencaustics/guide.h>

#include <cstdint>

struct Credit {
    oc::guide::Channel channel;
    uint32_t id;
    float w;
};
// Queues guide::credit of each credit, one a thread, on `stream` (a cudaStream_t).
void queue_credits(oc::guide::FeedbackView const& f, Credit const* credits, uint32_t n,
                   void* stream);
