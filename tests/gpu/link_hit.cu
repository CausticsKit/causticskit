// The two-module link test's hit groups (test_optix.cpp): pick's, then gather's.
#include "programs.h"

#include <opencaustics/optix_programs.h>

extern "C" __constant__ LinkParams params;

extern "C" __global__ void __intersection__pick() {
    oc::optix::photon_intersection(params.photons, oc::Kernel::Cone, params.weight);
}
extern "C" __global__ void __anyhit__pick() {
    oc::optix::photon_anyhit();
}

extern "C" __global__ void __intersection__gather() {
    oc::optix::gather_intersection(params.photons, oc::Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() {
    oc::optix::gather_anyhit<LinkVisit>();
}
