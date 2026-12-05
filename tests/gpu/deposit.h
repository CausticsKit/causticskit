// test_gpu_deposits.cpp's deposits, stored on the device (deposit.cu).
#pragma once

#include <opencaustics/gpu.h>

#include <cstdint>

struct Stored {
    oc::Deposit d;
    oc::RgbPhoton record;
    oc::PhotonTime t;
    uint32_t store; // 0: the slot is left as it is
};
// Queues DepositSlots::store of slot i's deposit where it has one, one a thread, on `stream` (a
// cudaStream_t); timed slots get its time.
void queue_stores(oc::gpu::DepositSlots<oc::RgbPhoton> const& slots, Stored const* wave, uint32_t n,
                  void* stream);
