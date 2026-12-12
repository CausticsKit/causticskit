// test_gpu_maps.cpp's spectral lookups (spectral.h) in a plain CUDA kernel, one query a thread.
#include "spectral.h"

namespace {

template <class R> __global__ void lookups_kernel(SpectralLookups<R> l, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        l(i);
}

} // namespace

template <class R> void queue_lookups(SpectralLookups<R> const& l, uint32_t n, void* stream) {
    lookups_kernel<R><<<(n + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(l, n);
}

template void queue_lookups(SpectralLookups<csk::RgbPhoton> const&, uint32_t, void*);
template void queue_lookups(SpectralLookups<csk::SpectralPassPhoton<3>> const&, uint32_t, void*);
template void queue_lookups(SpectralLookups<csk::SpectralPassPhoton<4>> const&, uint32_t, void*);
