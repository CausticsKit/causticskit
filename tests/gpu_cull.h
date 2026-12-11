// test_gpu_cull.cpp's marks and tests on the device (gpu_cull.cu).
#pragma once

#include <causticskit/cull.h>

#include <cstdint>

struct Ball {
    csk::Vec3f x;
    float r;
};
// Queued on `stream` (a cudaStream_t), one a thread: mask.mark of ball i, and kept[i] =
// mask.keeps(x[i]).
void queue_marks(csk::CullMaskView const& mask, Ball const* balls, uint32_t n, void* stream);
void queue_keeps(csk::CullMaskView const& mask, csk::Vec3f const* x, uint32_t n, uint8_t* kept,
                 void* stream);
