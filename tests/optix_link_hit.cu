// Hit groups of the two-module link test (test_optix.cpp): for pick, then for gather.
#include <causticskit/optix_programs.h>

#include "optix_params.h"

extern "C" __constant__ LinkParams params;

extern "C" __global__ void __intersection__pick() {
    csk::optix::photon_intersection(params.photons, csk::Kernel::Cone, params.weight);
}
extern "C" __global__ void __anyhit__pick() {
    csk::optix::photon_anyhit();
}

extern "C" __global__ void __intersection__gather() {
    csk::optix::gather_intersection(params.photons, csk::Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() {
    csk::optix::gather_anyhit<LinkVisit>();
}
