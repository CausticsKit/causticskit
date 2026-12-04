/* OpenCaustics GPU runtime: the C ABI (C99), on CUDA. CUDA's types cross it as integers and
   pointers, so it includes no CUDA header. A build without OPENCAUSTICS_ENABLE_GPU has every
   entry point, and each fails with OC_ERROR_UNSUPPORTED (ocDeviceSupports "gpu"). */
#pragma once

#include <opencaustics/opencaustics.h>

#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
extern "C" {
#endif
OC_API_NAMESPACE_BEGIN

typedef struct OCGpuDeviceDesc {
    uint32_t size;         /* sizeof(OCGpuDeviceDesc), so fields can be appended */
    uint32_t view_version; /* OC_VIEW_VERSION */
    int32_t cuda_device;   /* the CUDA device's ordinal in this process (0) */
} OCGpuDeviceDesc;

static inline void ocGpuDeviceDescInit(OCGpuDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = OC_VIEW_VERSION;
}

/* A device for GPU objects on one CUDA device. It is an OCDevice: ocRetainDevice,
   ocReleaseDevice, ocGetDeviceError, ocDeviceSupports and ocDeviceGetStat take it. Its errors
   go to the parent's callback (OCDeviceDesc.error); the parent may be null. Null on failure,
   with the error passed to the parent's callback and kept for ocGetDeviceError(NULL). */
OC_API OCDevice ocNewGpuDevice(OCDevice parent, const OCGpuDeviceDesc* desc) OC_NOEXCEPT;

OC_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif
