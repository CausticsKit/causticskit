// test_gpu_deposits.cpp's deposits, stored on the device (deposit.cu).
#pragma once

#include <causticskit/gpu.h>

#include <cstdint>

struct Stored {
    csk::Deposit d;
    csk::RgbPhoton record;
    csk::PhotonTime t;
    uint32_t store; // 0: the slot is left as it is
};
// Queues DepositSlots::store of slot i's deposit where it has one, one a thread, on `stream` (a
// cudaStream_t); timed slots get its time.
void queue_stores(csk::gpu::DepositSlots<csk::RgbPhoton> const& slots, Stored const* wave,
                  uint32_t n, void* stream);

// A beam and its key, as the host's device code appends it.
struct Appended {
    csk::beam::Header b;
    csk::RgbBeam record;
    csk::PhotonTime t;
    uint64_t key;
    uint32_t append; // 0: the beam is left out
};
// Queues BeamSlots::append of each of wave[0, n) to append, one a thread, on `stream`.
void queue_appends(csk::gpu::BeamSlots<csk::RgbBeam> const& slots, Appended const* wave, uint32_t n,
                   void* stream);
