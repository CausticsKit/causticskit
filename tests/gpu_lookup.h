// test_gpu_maps.cpp's kd lookups in a kernel (gpu_lookup.cu), counting their calls.
#pragma once

#include <causticskit/records.h>

#include <cstdint>

// Calls summed over a launch: accept's and weight's, seen's, the photons gather visits, and
// the queries that pick a photon.
struct LookupCalls {
    unsigned accept, weight, seen, found, picked;
};
// Queues, one a thread for i < n, csk::gather and csk::pick with seen of queries[i] over m,
// adding each call to *calls, on `stream` (a cudaStream_t).
void queue_counted_lookups(csk::PhotonMapView<csk::RgbPhoton> const& m, csk::Query const* queries,
                           uint32_t n, LookupCalls* calls, void* stream);
