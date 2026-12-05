// The KList test's programs (test_optix.cpp): KList<3> as oc::optix::gather's visitor.
#include "programs.h"

#include <opencaustics/optix_programs.h>

extern "C" __constant__ KListParams params;

extern "C" __global__ void __raygen__klist() {
    uint3 const l = optixGetLaunchIndex();
    oc::KList<3> list{l.x};
    oc::optix::gather(params.photons, params.queries[l.y], list);
    params.lists[l.y * optixGetLaunchDimensions().x + l.x] = list;
}
extern "C" __global__ void __intersection__klist() {
    oc::optix::gather_intersection(params.photons, oc::Kernel::Cone);
}
extern "C" __global__ void __anyhit__klist() {
    oc::optix::gather_anyhit<oc::KList<3>>();
}
