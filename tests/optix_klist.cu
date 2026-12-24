// Programs of the KList test (test_optix.cpp): KList<3> as the visitor of csk::optix::gather.
#include <causticskit/optix_programs.h>

#include "optix_params.h"

extern "C" __constant__ KListParams params;

extern "C" __global__ void __raygen__klist() {
    uint3 const l = optixGetLaunchIndex();
    csk::KList<3> list{l.x};
    csk::optix::gather(params.photons, params.queries[l.y], list);
    params.lists[l.y * optixGetLaunchDimensions().x + l.x] = list;
}
extern "C" __global__ void __intersection__klist() {
    csk::optix::gather_intersection(params.photons, csk::Kernel::Cone);
}
extern "C" __global__ void __anyhit__klist() {
    csk::optix::gather_anyhit<csk::KList<3>>();
}
