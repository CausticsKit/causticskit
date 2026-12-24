// Deposits stored and beams appended in CUDA kernels, for test_gpu_deposits.cpp (gpu_deposit.cu).
#pragma once

#include <causticskit/gpu.h>

#include <cstdint>

CSK_NAMESPACE_USE

struct Stored {
    csk::Deposit d;
    csk::RgbPhoton record;
    csk::PhotonTime t;
    uint32_t store; // 0: the slot is left as it is
};
// Queues PhotonSlots::store of wave[i] into slot i where wave[i].store is set, one per thread, on
// `stream` (a cudaStream_t). Timed slots also store wave[i].t.
void queue_stores(csk::PhotonSlots<csk::RgbPhoton> const& slots, Stored const* wave, uint32_t n,
                  void* stream);

// A beam and its key, as a host's device code appends them.
struct Appended {
    csk::beam::Header b;
    csk::RgbBeam record;
    csk::PhotonTime t;
    uint64_t key;
    uint32_t append; // 0: the beam is left out
};
// Queues BeamSlots::append of each wave[i] with `append` set, one per thread, on `stream`.
void queue_appends(csk::BeamSlots<csk::RgbBeam> const& slots, Appended const* wave, uint32_t n,
                   void* stream);
