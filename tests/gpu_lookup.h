// Tree lookups and ray visits in CUDA kernels, for test_gpu_maps.cpp (gpu_lookup.cu, gpu_ray.cu).
#pragma once

#include <causticskit/gpu.h>
#include <causticskit/records.h>

#include <cstdint>

CSK_NAMESPACE_USE

// Counts summed over a launch: calls of accept, calls of weight, calls of seen with a finite
// weight, photons that gather visits (found) and queries that pick a photon (picked).
struct LookupCalls {
    unsigned accept, weight, seen, found, picked;
};
// Queues csk::gather and csk::pick (with a seen callback) of queries[i] over m, one query per
// thread, on `stream` (a cudaStream_t). The counts are added to *calls.
void queue_counted_lookups(csk::PhotonMapView<csk::RgbPhoton> const& m, csk::Query const* queries,
                           uint32_t n, LookupCalls* calls, void* stream);
// Queues out[k] = csk::ray_visit of pair k of a ray find over m, one pair per thread, on `stream`.
// m is the view of a NONE map or the photons of an accel map. gpu_ray.cu is compiled without
// fused multiply-adds, to match the CPU's arithmetic.
void queue_ray_visits(csk::PhotonMapView<csk::RgbPhoton> const& m, csk::RayQuery const* rays,
                      csk::PairsView const& p, csk::Kernel k, csk::RayVisit* out, void* stream);
void queue_ray_visits(csk::optix::Photons<csk::RgbPhoton> const& m, csk::RayQuery const* rays,
                      csk::PairsView const& p, csk::Kernel k, csk::RayVisit* out, void* stream);
