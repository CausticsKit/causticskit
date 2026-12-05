// test_gpu_fault.cpp's sticky fault: a store through a null pointer, an illegal address.
#include <cuda_runtime_api.h>

namespace {

__global__ void store(int* p) {
    *p = 1;
}

} // namespace

void queue_fault(cudaStream_t stream) {
    store<<<1, 1, 0, stream>>>(nullptr);
}
