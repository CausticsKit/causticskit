/* OpenCaustics runtime: the C ABI (C99). Builds, learning, memory, errors and
   threads; lookups, warps and MIS are the core's C++ headers (core.h). */
#pragma once

#include <opencaustics/common.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
extern "C" {
#endif
OC_API_NAMESPACE_BEGIN

typedef enum OCError {
    OC_ERROR_NONE = 0,
    OC_ERROR_UNKNOWN,
    OC_ERROR_INVALID_ARGUMENT,
    OC_ERROR_INVALID_OPERATION,
    OC_ERROR_OUT_OF_MEMORY,   /* the budget, the memory callback or the allocator refused */
    OC_ERROR_CAPACITY,        /* a pass outgrew its capacity and failed as a whole */
    OC_ERROR_UNSUPPORTED,     /* not in this build, or a combination v1 refuses */
    OC_ERROR_VERSION_MISMATCH /* the host was compiled against another view layout */
} OCError;

/* OIIO ErrorHandler's categories. */
typedef enum OCSeverity { OC_SEVERITY_ERROR = 0, OC_SEVERITY_WARNING, OC_SEVERITY_INFO } OCSeverity;

/* The callbacks may run concurrently on any thread and must not throw. */
typedef void (*OCErrorFunction)(void* user, OCError code, OCSeverity severity, const char* message);
/* Embree's memory monitor: bytes > 0 before an allocation (post = false), < 0 after a
   release (post = true); returning false refuses the allocation. */
typedef bool (*OCMemoryFunction)(void* user, int64_t bytes, bool post);
/* A host task system: run task(task_user, i) for every i < count, on any threads, and
   return when all have run. The runtime never depends on the order. */
typedef void (*OCTaskFunction)(void* task_user, uint32_t index);
typedef void (*OCDispatchFunction)(void* user, uint32_t count, OCTaskFunction task,
                                   void* task_user);

typedef struct OCDeviceImpl* OCDevice;

typedef struct OCDeviceDesc {
    uint32_t size;         /* sizeof(OCDeviceDesc), so fields can be appended */
    uint32_t view_version; /* OC_VIEW_VERSION */
    uint32_t threads;      /* worker cap, at most INT_MAX; 0: all */
    int64_t memory_budget; /* bytes, >= 0; 0: unlimited */
    OCErrorFunction error;
    void* error_user;
    OCMemoryFunction memory;
    void* memory_user;
    OCDispatchFunction dispatch; /* null: the default backend */
    void* dispatch_user;
} OCDeviceDesc;

static inline void ocDeviceDescInit(OCDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = OC_VIEW_VERSION;
}

OC_API uint32_t ocGetVersion(void) OC_NOEXCEPT; /* OC_VERSION of the library */
OC_API const char* ocGetVersionString(void) OC_NOEXCEPT;

/* Null on failure, with the error passed to desc->error if there is one and kept for
   ocGetDeviceError(NULL). */
OC_API OCDevice ocNewDevice(const OCDeviceDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainDevice(OCDevice device) OC_NOEXCEPT;
OC_API void ocReleaseDevice(OCDevice device) OC_NOEXCEPT;

/* The calling thread's first error on the device since its last call, and the message,
   valid until the thread's next call on the device or the device's destruction; clears
   it. With a null device, the thread's last failed ocNewDevice (Embree's and OIDN's
   model). Out of memory, an error may have reached only desc->error. */
OC_API OCError ocGetDeviceError(OCDevice device, const char** message) OC_NOEXCEPT;

/* Whether this build has a feature: "beams", "gpu", "tbb". */
OC_API bool ocDeviceSupports(OCDevice device, const char* feature) OC_NOEXCEPT;

/* A counter or timing by name (OSL's stat: attributes), e.g. "memory.bytes". */
OC_API bool ocDeviceGetStat(OCDevice device, const char* name, double* value) OC_NOEXCEPT;

OC_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif
