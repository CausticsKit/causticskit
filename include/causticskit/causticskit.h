/* CausticsKit runtime: the C ABI (C99). Builds, learning, memory, errors and threads; lookups,
   warps and MIS are the core's C++ headers (core.h). Every object keeps its device alive and
   reports errors on it.

   One type a concept, on a CPU or a GPU device. A call the object's device cannot do fails with
   CSK_ERROR_INVALID_OPERATION. CUDA's and OptiX's types cross as integers and pointers, so no
   CUDA or OptiX header is included; a build without CAUSTICSKIT_ENABLE_GPU fails
   cskNewGpuDevice with CSK_ERROR_UNSUPPORTED (cskDeviceSupports "gpu").

   Threads: appends, credits and lookups may come from any thread during rendering; builds,
   clears, updates and resets run between passes. Calls on one GPU object must not overlap.
   The runtime's CPU tasks run with flush-to-zero and denormals-are-zero; lookups run in the
   calling thread's floating-point mode.

   GPU: a call makes the device's CUDA context current, restores the thread's on return and
   queues its work on the device's stream. A CUDA error pending that is not the library's fails
   the call with CSK_ERROR_DEVICE and is left to its owner; releases free all the same.
   Uploads, copies, builds, collects, compacts, downloads and finds wait for the stream; clears,
   discards and Get calls do not. */
#pragma once

#include <causticskit/common.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
extern "C" {
#endif
CSK_API_NAMESPACE_BEGIN

typedef enum CSKError {
    CSK_ERROR_NONE = 0,
    CSK_ERROR_UNKNOWN,
    CSK_ERROR_INVALID_ARGUMENT,
    CSK_ERROR_INVALID_OPERATION, /* not on this kind of device, or not in this state */
    CSK_ERROR_OUT_OF_MEMORY,     /* the budget, the memory callback or the allocator refused */
    CSK_ERROR_CAPACITY,          /* a store outgrew its capacity, or a map its structure's limit */
    CSK_ERROR_UNSUPPORTED,       /* not in this build, or a combination v1 refuses */
    CSK_ERROR_VERSION_MISMATCH,  /* the host's view layout or OptiX ABI is another */
    CSK_ERROR_DEVICE             /* a CUDA or OptiX call failed; the message names it */
} CSKError;

/* OIIO ErrorHandler's categories. */
typedef enum CSKSeverity {
    CSK_SEVERITY_ERROR = 0,
    CSK_SEVERITY_WARNING,
    CSK_SEVERITY_INFO
} CSKSeverity;

/* The callbacks may run concurrently on any thread and must not throw. */
typedef void (*CSKErrorFunction)(void* user, CSKError code, CSKSeverity severity,
                                 const char* message);
/* Embree's memory monitor: bytes > 0 before an allocation (post = false), < 0 after a
   release (post = true); returning false refuses the allocation. */
typedef bool (*CSKMemoryFunction)(void* user, int64_t bytes, bool post);
/* A host task system: run task(task_user, i) for every i < count, on any threads, and
   return when all have run. The runtime never depends on the order. */
typedef void (*CSKTaskFunction)(void* task_user, uint32_t index);
typedef void (*CSKDispatchFunction)(void* user, uint32_t count, CSKTaskFunction task,
                                    void* task_user);
/* The host's work on photons [first, last) of a run, or on a find's queries. */
typedef void (*CSKRangeFunction)(void* user, uint64_t first, uint64_t last);

/* ----------------------------------------------------------------- devices */

typedef struct CSKDeviceImpl* CSKDevice;

/* OIDN's maxMemoryMB -1: the library picks the budget. CPU: the physical RAM, or 1 GiB where it
   cannot be read. GPU: the CUDA device's free memory less 225 MiB, plus what the device holds;
   refused where no more is free. 225 MiB is TensorFlow's MinSystemMemory below 2 GiB free
   (core/common_runtime/gpu/gpu_device.cc), here at any size: the driver, runtime and OptiX took
   at most 36 MiB after the budget was read, on an RTX 4070 Laptop, where TensorFlow's tier
   for compute capability 8 (1536 MiB) would leave 1.3 GiB more unused. A host with large device
   allocations of its own makes them resident before it makes the device. */
#define CSK_MEMORY_BUDGET_AUTO INT64_C(-1)

typedef struct CSKDeviceDesc {
    uint32_t size;         /* sizeof(CSKDeviceDesc), so fields can be appended */
    uint32_t view_version; /* CSK_VIEW_VERSION */
    uint32_t threads;      /* the default backend's worker cap, at most INT_MAX; 0: all */
    /* CSK_MEMORY_BUDGET_AUTO (the default), 0 for unlimited, or bytes */
    int64_t memory_budget;
    CSKErrorFunction error;
    void* error_user;
    CSKMemoryFunction memory;
    void* memory_user;
    /* Null: the default backend. A beam map's BVH build runs on Embree's tasking either way;
       to confine it, pass an rtc_device made with "threads=N" (CSKBeamMapDesc). */
    CSKDispatchFunction dispatch;
    void* dispatch_user;
} CSKDeviceDesc;

static inline void cskDeviceDescInit(CSKDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = CSK_VIEW_VERSION;
    d->memory_budget = CSK_MEMORY_BUDGET_AUTO;
}

/* The host's device memory, as cuda::mr's stream-ordered resource: `bytes` aligned to
   `alignment` (a power of two, at most 128) on the device's context, which is current; NULL
   refuses. free gets each pointer back with its bytes and alignment once the work using it is
   queued on `stream`, and must not reuse it before that work has run (as cudaFreeAsync). */
typedef void* (*CSKGpuAllocFunction)(void* user, void* stream, size_t bytes, size_t alignment);
typedef void (*CSKGpuFreeFunction)(void* user, void* stream, void* ptr, size_t bytes,
                                   size_t alignment);

typedef struct CSKGpuDeviceDesc {
    uint32_t size;
    uint32_t view_version; /* CSK_VIEW_VERSION */
    int32_t cuda_device;   /* cudaSetDevice's ordinal, in CUDA_DEVICE_ORDER (fastest first) */
    void* cuda_context;    /* a CUcontext on cuda_device, or NULL for its primary context */
    void* stream;          /* a cudaStream_t of that context, or NULL for its legacy stream */
    /* An OptixDeviceContext on that context, or NULL. With one, the host's function table
       (&OPTIX_FUNCTION_TABLE_SYMBOL) and its OPTIX_ABI_VERSION, which must be the runtime's;
       csk::GpuDeviceDesc fills both. */
    void* optix_context;
    const void* optix_function_table;
    uint32_t optix_abi_version;
    int64_t memory_budget;  /* as CSKDeviceDesc's */
    CSKErrorFunction error; /* NULL: the parent's, if any */
    void* error_user;
    CSKGpuAllocFunction alloc; /* both or neither; NULL: cudaMalloc and cudaFree */
    CSKGpuFreeFunction free;
    void* alloc_user;
} CSKGpuDeviceDesc;

static inline void cskGpuDeviceDescInit(CSKGpuDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = CSK_VIEW_VERSION;
    d->memory_budget = CSK_MEMORY_BUDGET_AUTO;
}

CSK_API uint32_t cskRuntimeGetVersion(void) CSK_NOEXCEPT; /* CSK_VERSION of the library */

/* Null on failure, with the error passed to desc->error and kept for cskDeviceGetError(NULL). */
CSK_API CSKDevice cskNewDevice(const CSKDeviceDesc* desc) CSK_NOEXCEPT;
/* A device on one CUDA device. The parent, a CPU device or NULL, is kept alive by it and holds
   its host copies. The desc's CUDA and OptiX objects stay the host's and must outlive it. */
CSK_API CSKDevice cskNewGpuDevice(CSKDevice parent, const CSKGpuDeviceDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainDevice(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskReleaseDevice(CSKDevice device) CSK_NOEXCEPT;

/* The calling thread's first error on the device since its last call, and its message, valid
   until the thread's next call on the device; clears it. With NULL, the thread's last failed
   device creation (Embree's and OIDN's model). */
CSK_API CSKError cskDeviceGetError(CSKDevice device, const char** message) CSK_NOEXCEPT;

/* Whether this build has a feature: "beams", "gpu", "tbb". */
CSK_API bool cskDeviceSupports(CSKDevice device, const char* feature) CSK_NOEXCEPT;

/* As CSKDeviceDesc.memory_budget, from any thread, for later reservations (OIIO's
   max_memory_MB); bytes held stay held. */
CSK_API bool cskDeviceSetMemoryBudget(CSKDevice device, int64_t bytes) CSK_NOEXCEPT;

/* A counter by name (OSL's stat: attributes): "memory.bytes", "memory.budget" (0: unlimited);
   summed over the device's life: "device.dispatches", "deposits.failed", "photon_map.deposits",
   "beam_map.beams", "beam_map.pieces", "beam_map.build_seconds", "guide.build_seconds",
   "photon_map.build_seconds" and its phases' "photon_map.<phase>_seconds" (take, copy, top,
   bottom, payload, radius, reach). False for another name. */
CSK_API bool cskDeviceGetStat(CSKDevice device, const char* name, double* value) CSK_NOEXCEPT;

/* ----------------------------------------------------------------- records */

/* A deposit as the library stores it (csk::PhotonNode): the host sets pos, host_bits and
   radius (the Deposited policy's, or a query's clip); the build sets the rest. */
typedef struct CSKPhotonHeader {
    float pos[3];
    float radius;
    float csk_reserved;
    uint16_t csk_reserved2;
    uint16_t host_bits;
} CSKPhotonHeader;

/* A beam segment and its kernel's width (csk::beam::Header). radius and cone_slope >= 0, and
   its widest box within +-1.844e18 (Embree's range); a beam map refuses others. */
typedef struct CSKBeamHeader {
    float p0[3];
    float p1[3];
    float radius; /* the kernel's width at p0 */
    uint16_t csk_reserved;
    uint16_t host_bits;
    float cone_slope; /* its growth a unit of length along the beam */
} CSKBeamHeader;

/* csk::beam::PixelFootprint: no beam is narrower than angle times its distance from eye;
   angle 0 for none. */
typedef struct CSKPixelFootprint {
    float eye[3];
    float angle;
} CSKPixelFootprint;

/* A timed deposit's path time and kernel half width, fractions of the shutter
   (csk::PhotonTime); h = 1 is the whole shutter. A photon's: the host leaves h below 1 where
   the path met something that moves, and the build sets it. A beam's h is the host's, kept as
   given (outside (0, 1): the whole shutter); e.g. csk::radius::global(h0, alpha, pass, 2), with
   its radius global(r0, alpha, pass, 2) [Mar19 eq. 18, sec. 5: beta_R = beta_T = 1/2]. */
typedef struct CSKPhotonTime {
    float t;
    float h;
} CSKPhotonTime;

/* ---------------------------------------------------------------- deposits */

/* A store of photon deposits (CSKPhotonDeposits) or beams (CSKBeamDeposits). On the CPU, threads
   append to blocks, which a build takes in block order. On a GPU, device code fills a wave's slots
   and Compact appends them to the store. A map's build takes the store, leaving it empty. */
typedef struct CSKDepositsDesc {
    uint32_t size;
    uint32_t record_bytes; /* the host's payload per deposit; 0 for none */
    bool timed;            /* every deposit has a CSKPhotonTime */
    /* Deposits, at most 2^32 - 1, or 0: on the CPU derived from the budget's headroom over
       3 x (header + record_bytes + 8 if timed) bytes, a deposit's peak with its build;
       on a GPU, slots. A GPU beam store grows past it. */
    int64_t capacity;
    uint32_t slots; /* GPU: a wave's, 1 to INT_MAX (CUB's); a beam store grows them */
} CSKDepositsDesc;

static inline void cskDepositsDescInit(CSKDepositsDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

typedef struct CSKPhotonDepositsImpl* CSKPhotonDeposits;
typedef struct CSKBeamDepositsImpl* CSKBeamDeposits;

/* desc NULL: cskDepositsDescInit's. */
CSK_API CSKPhotonDeposits cskNewPhotonDeposits(CSKDevice device,
                                               const CSKDepositsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainPhotonDeposits(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskReleasePhotonDeposits(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API CSKBeamDeposits cskNewBeamDeposits(CSKDevice device,
                                           const CSKDepositsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainBeamDeposits(CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskReleaseBeamDeposits(CSKBeamDeposits deposits) CSK_NOEXCEPT;

/* CPU. Appends n headers, n records and, timed, n times to block `block`; any thread, one at a
   time per block. Deposits with a non-finite position (a beam: either end), t or h are
   dropped. Past the capacity or the budget the store fails as a whole: false with the error,
   then every append returns false without one, until a build or Clear takes it. */
CSK_API bool cskPhotonDepositsAppend(CSKPhotonDeposits deposits, uint32_t block,
                                     const CSKPhotonHeader* headers, const void* records,
                                     const CSKPhotonTime* times, uint32_t n) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsAppend(CSKBeamDeposits deposits, uint32_t block,
                                   const CSKBeamHeader* headers, const void* records,
                                   const CSKPhotonTime* times, uint32_t n) CSK_NOEXCEPT;

/* Empties the store and ends its failure; on a GPU, also zeroes the slots' flags and drops a
   wave's appends, on the stream. */
CSK_API bool cskPhotonDepositsClear(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsClear(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* The deposits held. After CSK_ERROR_CAPACITY a host retries over n x capacity / offered
   photons, so it counts what it offered. */
CSK_API int64_t cskPhotonDepositsGetCount(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API int64_t cskBeamDepositsGetCount(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* The desc's capacity, or the one derived or grown; INT64_MAX if unlimited. */
CSK_API int64_t cskPhotonDepositsGetCapacity(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API int64_t cskBeamDepositsGetCapacity(CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskPhotonDepositsHasFailed(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsHasFailed(CSKBeamDeposits deposits) CSK_NOEXCEPT;

/* GPU. Where device code leaves a wave's deposits (csk::PhotonSlots): slot i's node, record and
   time, then stored[i] = 1. Device pointers, until the store's release. */
typedef struct CSKGpuPhotonSlots {
    CSKPhotonHeader* nodes;
    void* records;        /* NULL without records */
    CSKPhotonTime* times; /* a timed store's, else NULL */
    uint8_t* stored;
    uint32_t n;
} CSKGpuPhotonSlots;

/* GPU. Where device code appends a wave's beams (csk::BeamSlots): slot i = (*count)++ if i < n,
   keys[i] its place in the store. Device pointers, until a Compact grows them. */
typedef struct CSKGpuBeamSlots {
    CSKBeamHeader* headers;
    void* records;
    CSKPhotonTime* times;
    uint64_t* keys;
    uint64_t* count; /* the wave's appends, past n too */
    uint32_t n;
} CSKGpuBeamSlots;

/* GPU arrays of deposits or beams in device memory: a store's (GetArrays), or the host's own for
   a map's BuildArrays. */
typedef struct CSKGpuPhotonArrays {
    uint32_t size;
    const CSKPhotonHeader* nodes;
    const void* records;        /* NULL without records */
    const CSKPhotonTime* times; /* timed, else NULL */
    uint32_t count;
    uint32_t record_bytes;
} CSKGpuPhotonArrays;

typedef struct CSKGpuBeamArrays {
    uint32_t size;
    const CSKBeamHeader* headers;
    const void* records;
    const CSKPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
} CSKGpuBeamArrays;

CSK_API bool cskPhotonDepositsGetSlots(CSKPhotonDeposits deposits,
                                       CSKGpuPhotonSlots* slots) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsGetSlots(CSKBeamDeposits deposits, CSKGpuBeamSlots* slots) CSK_NOEXCEPT;
/* GPU. Appends the stored slots of [0, count) with a finite position, t and h, in slot order,
   and zeroes their flags; syncs. Past the capacity the store fails as a whole, as an append
   does. */
CSK_API bool cskPhotonDepositsCompact(CSKPhotonDeposits deposits, uint32_t count) CSK_NOEXCEPT;
/* GPU. Appends the wave's beams in key order, growing the store; syncs. A wave past its slots
   keeps none: the slots grow and the call fails with CSK_ERROR_CAPACITY (a warning), for the
   host to take the slots again and append the wave anew. */
CSK_API bool cskBeamDepositsCompact(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* GPU. The store, valid until the next Compact, Download, Clear or build. */
CSK_API bool cskPhotonDepositsGetArrays(CSKPhotonDeposits deposits,
                                        CSKGpuPhotonArrays* arrays) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsGetArrays(CSKBeamDeposits deposits,
                                      CSKGpuBeamArrays* arrays) CSK_NOEXCEPT;
/* GPU. Appends the store to block `block` of `into`, a CPU store of the same record_bytes and
   timing, through a host copy the device's parent accounts for; syncs, then empties the store.
   A failed copy keeps the store for a retry; where `into` refuses, the store is dropped. */
CSK_API bool cskPhotonDepositsDownload(CSKPhotonDeposits deposits, CSKPhotonDeposits into,
                                       uint32_t block) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsDownload(CSKBeamDeposits deposits, CSKBeamDeposits into,
                                     uint32_t block) CSK_NOEXCEPT;

/* ------------------------------------------------------------- photon maps */

/* Knn: a deposit with fewer than knn others within max_radius gets max_radius: infinite by
   default, no source: on S0's caustic at 2^12-2^18 photons, its efficiency 1 / (MSE x pass
   time) was 5.6, 2.0, 0.90 and 1.04x that under Mitsuba 0.6's cap (photonmapper.cpp
   causticLookupRadius), and 0.80-1.15x that under Jen01c 5.2.3's, which needs display units. A
   cap prunes the search [Jen01c 2.3.4] and maintains the quality in dim regions [CJ02 7.1].
   Deposited: a radius of 0 is never found; NaN or negative fails the build. An infinite radius
   is found by every query with a finite r > 0. */
typedef enum CSKRadiusPolicy {
    CSK_RADIUS_KNN = 0,   /* distance to the knn-th nearest deposit, at most max_radius */
    CSK_RADIUS_GLOBAL,    /* csk::radius::global(r0, alpha, pass, dims) for every deposit */
    CSK_RADIUS_PER_QUERY, /* +inf: each query's radius, finite and > 0; a gather, pick or find
                             at any other returns at once with none */
    CSK_RADIUS_DEPOSITED  /* the radius the host wrote at the deposit */
} CSKRadiusPolicy;

typedef struct CSKRadiusDesc {
    uint32_t size;
    CSKRadiusPolicy policy;
    uint32_t knn;     /* Knn: Np (16, CK20 7.1's photons merged a lookup) */
    float max_radius; /* Knn: the cap; also the time search's */
    float r0;         /* Global */
    float alpha;      /* Global (2/3) */
    uint32_t pass;    /* Global: 0 for the first */
    uint32_t dims;    /* Global: 2 on surfaces and along rays [PPB11 4], 3 at points in volumes */
} CSKRadiusDesc;

static inline void cskRadiusDescInit(CSKRadiusDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->knn = 16;
    d->max_radius = 3.40282347e38f;
    d->alpha = 2.0f / 3.0f;
    d->dims = 2;
}

/* Embree's RTCBuildQuality values; on a GPU, OptiX's PREFER_FAST_BUILD, none or
   PREFER_FAST_TRACE. */
typedef enum CSKBuildQuality {
    CSK_BUILD_QUALITY_LOW = 0,
    CSK_BUILD_QUALITY_MEDIUM,
    CSK_BUILD_QUALITY_HIGH
} CSKBuildQuality;

/* A GPU map's acceleration structure, built by OptiX. IAS: one instance of the map's GAS, with
   the desc's sbt_offset and visibility_mask. GAS: the bare GAS, under the host's own instances.
   NONE: arrays for the core's kd walk (the only one without an OptiX context). */
typedef enum CSKGpuAccel {
    CSK_GPU_ACCEL_IAS = 0,
    CSK_GPU_ACCEL_GAS,
    CSK_GPU_ACCEL_NONE
} CSKGpuAccel;

/* geometry_flags' default: REQUIRE_SINGLE_ANYHIT_CALL, which the library's lookups need. */
#define CSK_GPU_GEOMETRY_FLAGS_DEFAULT 0xFFFFFFFFu

typedef struct CSKGpuAccelDesc {
    CSKGpuAccel accel;
    uint32_t sbt_offset;      /* IAS */
    uint32_t visibility_mask; /* IAS */
    uint32_t geometry_flags;  /* OptixGeometryFlags of the GAS's input */
    bool compact;             /* compacted after the build, where that is smaller */
} CSKGpuAccelDesc;

/* A field its device does not use is ignored. */
typedef struct CSKPhotonMapDesc {
    uint32_t size;
    /* CPU: a GPU device that finds Knn radii (<= 64 neighbours). The map keeps it alive, so
       its CUDA objects must outlive the map. The map is the CPU's bit for bit but where a
       squared distance is subnormal. What fails there is a warning, and the CPU finds them.
       NULL: the CPU. */
    CSKDevice knn_device;
    CSKBuildQuality build_quality; /* GPU (HIGH) */
    CSKGpuAccelDesc gpu;
} CSKPhotonMapDesc;

static inline void cskPhotonMapDescInit(CSKPhotonMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->build_quality = CSK_BUILD_QUALITY_HIGH;
    d->gpu.accel = CSK_GPU_ACCEL_IAS;
    d->gpu.visibility_mask = 0xFF;
    d->gpu.geometry_flags = CSK_GPU_GEOMETRY_FLAGS_DEFAULT;
    d->gpu.compact = true;
}

typedef struct CSKPhotonMapImpl* CSKPhotonMap;

/* What the core's PhotonMapView (nodes, records) and csk::optix's programs (photons, handle)
   read, in the map's device's memory, valid until the next build, upload, copy, download into
   it, or clear. */
typedef struct CSKPhotonMapData {
    const CSKPhotonHeader* nodes; /* kd order; NULL under an IAS or GAS */
    const void* records;          /* the host's, in the same order */
    /* IAS or GAS: count photons (csk::optix::Photon<R>), each its record, then at the next
       multiple of 4 B its node; else NULL */
    const void* photons;
    const CSKPhotonTime* times; /* timed, else NULL */
    uint32_t count;
    uint32_t record_bytes;
    /* 0 at first. A CPU build or clear takes one no other map or guide has had, a download the
       GPU map's; a GPU map takes the copied map's, a device build its own, and a clear 0. */
    uint32_t generation;
    CSKRadiusPolicy policy; /* the last build's, or the copied map's */
    uint64_t handle; /* the OptixTraversableHandle; 0 with NONE or PerQuery, on the CPU or empty */
    float lo[3], hi[3]; /* the deposits' box; lo > hi when empty or unknown */
} CSKPhotonMapData;

/* desc NULL: cskPhotonMapDescInit's. */
CSK_API CSKPhotonMap cskNewPhotonMap(CSKDevice device, const CSKPhotonMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainPhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;
CSK_API void cskReleasePhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;

/* Builds over a store of the map's device, taking its deposits. Every build first empties the
   map, so a refused or failed one leaves it empty. A failed store fails the build with its error
   and is emptied. Refused arguments leave the store as it was:
   timed deposits take Knn only (CSK_ERROR_UNSUPPORTED). On a GPU: Knn of at most 64 neighbours,
   no structure for PerQuery under an IAS or GAS (FindPairs boxes the queries), and the map's kd
   order (under NONE or for Knn) differs from the CPU's within leaves and at ties. A host retries
   CSK_ERROR_CAPACITY or OUT_OF_MEMORY over fewer photons, as cskPhotonMapRunPasses does. */
CSK_API bool cskPhotonMapBuild(CSKPhotonMap map, CSKPhotonDeposits deposits,
                               const CSKRadiusDesc* radius) CSK_NOEXCEPT;

/* Photons [0, count) in as many builds as the store's capacity and the memory allow, each over a
   range [first, last), in order: trace(user, first, last) deposits the range (on a GPU, queues
   its waves and compacts them), the map is built, and use(user, first, last) reads it. Each
   range first empties the map and the store. A build out of room is retried over the first half
   of its range, which the store keeps for later runs, unless the radius is Knn: a Knn run is one
   build. The functions run on the calling thread (on a GPU, with the map's context current) and
   must not throw. */
CSK_API bool cskPhotonMapRunPasses(CSKPhotonMap map, CSKPhotonDeposits deposits,
                                   const CSKRadiusDesc* radius, uint64_t count,
                                   CSKRangeFunction trace, CSKRangeFunction use,
                                   void* user) CSK_NOEXCEPT;

/* Empties the map and frees its memory (a GPU map keeps its pick's pipeline). */
CSK_API void cskPhotonMapClear(CSKPhotonMap map) CSK_NOEXCEPT;
CSK_API bool cskPhotonMapGetData(CSKPhotonMap map, CSKPhotonMapData* data) CSK_NOEXCEPT;

/* GPU. As Build, over the host's own arrays in the map's device's memory, which it copies. */
CSK_API bool cskPhotonMapBuildArrays(CSKPhotonMap map, const CSKGpuPhotonArrays* arrays,
                                     const CSKRadiusDesc* radius) CSK_NOEXCEPT;
/* GPU. Copies a CPU map in its kd order and builds the structure over the deposits' balls (not
   for PerQuery, as Build); at the CPU map's generation, no CUDA call. The CPU map must not change
   meanwhile. */
CSK_API bool cskPhotonMapUpload(CSKPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* GPU. Copies the map into a CPU map as a CPU build would hold it, at its generation. */
CSK_API bool cskPhotonMapDownload(CSKPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* GPU. Copies another GPU map, of any GPU device, by unified addressing; xpu builds on one GPU
   and copies to the others. A failure on `from`'s device leaves both maps as they were. */
CSK_API bool cskPhotonMapCopyFrom(CSKPhotonMap map, CSKPhotonMap from) CSK_NOEXCEPT;

typedef enum CSKKernel { CSK_KERNEL_CONE = 0, CSK_KERNEL_UNIFORM } CSKKernel;

/* --------------------------------------------------------------- beam maps */

/* A field its device does not use is ignored. */
typedef struct CSKBeamMapDesc {
    uint32_t size;
    CSKBuildQuality build_quality;     /* the BVH's (HIGH); on a GPU, OptiX's preference */
    CSKPixelFootprint pixel_footprint; /* the beams' (csk::beam::width); none */
    /* CPU: an RTCDevice whose memory monitor accounts for ours, or NULL for the library's own.
       Ours asks Embree for all threads: a host that caps them with "threads=N" passes its own. */
    void* rtc_device;
    CSKGpuAccelDesc gpu;
} CSKBeamMapDesc;

static inline void cskBeamMapDescInit(CSKBeamMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->build_quality = CSK_BUILD_QUALITY_HIGH;
    d->gpu.accel = CSK_GPU_ACCEL_IAS;
    d->gpu.visibility_mask = 0xFF;
    d->gpu.geometry_flags = CSK_GPU_GEOMETRY_FLAGS_DEFAULT;
    d->gpu.compact = true;
}

typedef struct CSKBeamMapImpl* CSKBeamMap;

/* In the map's device's memory, valid until the next build, upload, copy, download into it, or
   clear. */
typedef struct CSKBeamMapData {
    const CSKBeamHeader* headers;
    const void* records;
    const CSKPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* as CSKPhotonMapData's */
    uint64_t handle;     /* GPU: the OptixTraversableHandle; else 0 */
    /* GPU IAS or GAS: the structure's primitives, a csk::beam::GpuPiece each (BeamMapView::hit);
       else NULL */
    const void* pieces;
    /* the desc's, or a copied map's until the next build or clear */
    CSKPixelFootprint pixel_footprint;
} CSKBeamMapData;

/* csk::beam::Query: a ray, its origin and dir within +-1.844e18, t_near and t_far >= 0. */
typedef struct CSKBeamQuery {
    float origin[3];
    float dir[3];
    float t_near;
    float t_far;
    float u_width;
    float w_pixel;
    float time;
} CSKBeamQuery;

/* csk::beam::Hit */
typedef struct CSKBeamHit {
    float dir[3];
    float s;
    float tc;
    float d_cam;
    float k;
    float sin_theta;
} CSKBeamHit;

/* Called for every beam the query's window meets whose time kernel is > 0. Must not throw. */
typedef void (*CSKBeamVisitFunction)(void* user, uint32_t index, const CSKBeamHit* hit,
                                     float time_weight);

/* Unsupported without beams (cskDeviceSupports "beams"). desc NULL: cskBeamMapDescInit's. */
CSK_API CSKBeamMap cskNewBeamMap(CSKDevice device, const CSKBeamMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
CSK_API void cskReleaseBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
/* Builds over a store of the map's device, taking its beams, as cskPhotonMapBuild; a timed
   store's times as they are. The beams are cut under the pixel footprint into pieces (CPU: 16
   widths long; GPU: 8), so the structure grows with their lengths over their widths. */
CSK_API bool cskBeamMapBuild(CSKBeamMap map, CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskBeamMapClear(CSKBeamMap map) CSK_NOEXCEPT;
CSK_API bool cskBeamMapGetData(CSKBeamMap map, CSKBeamMapData* data) CSK_NOEXCEPT;
/* CPU, any thread. */
CSK_API bool cskBeamMapGather(CSKBeamMap map, const CSKBeamQuery* query, CSKBeamVisitFunction visit,
                              void* user) CSK_NOEXCEPT;
/* GPU. As Build, over the host's own arrays in the map's device's memory. */
CSK_API bool cskBeamMapBuildArrays(CSKBeamMap map, const CSKGpuBeamArrays* arrays) CSK_NOEXCEPT;
/* GPU. Copies a CPU beam map and builds its pieces and structure; at its generation, no CUDA
   call. */
CSK_API bool cskBeamMapUpload(CSKBeamMap map, CSKBeamMap cpu) CSK_NOEXCEPT;
/* GPU. Copies the map's beams into a CPU map, which cuts and builds them as a CPU build would,
   under the map's pixel footprint and at its generation. */
CSK_API bool cskBeamMapDownload(CSKBeamMap map, CSKBeamMap cpu) CSK_NOEXCEPT;
/* GPU. As Upload, from another GPU map of any GPU device, by unified addressing; xpu builds on one
   GPU and copies to the others. No work runs on `from`'s device, and a failure leaves the map
   empty. */
CSK_API bool cskBeamMapCopyFrom(CSKBeamMap map, CSKBeamMap from) CSK_NOEXCEPT;

/* ------------------------------------------------------------ pairs, picks */

/* Points that look a GPU photon map up, in its device's memory: count positions, three floats
   each, x_stride bytes apart; where not NULL, a radius each (csk::Query::r: > 0 clips each
   deposit's) and a camera time each (< 0: none). A stride of 0 is the item's size; pointers and
   strides are multiples of 4. */
typedef struct CSKGpuQueries {
    uint32_t size;
    const float* x;
    uint32_t x_stride;
    const float* r;
    uint32_t r_stride;
    const float* time;
    uint32_t time_stride;
    uint32_t count;
} CSKGpuQueries;

static inline void cskGpuQueriesInit(CSKGpuQueries* q) {
    memset(q, 0, sizeof(*q));
    q->size = sizeof(*q);
}

/* Camera windows that look a GPU beam map up: count CSKBeamQuery in its device's memory, stride
   bytes apart (0: sizeof(CSKBeamQuery)); pointer and stride multiples of 4. */
typedef struct CSKGpuBeamQueries {
    uint32_t size;
    const CSKBeamQuery* queries;
    uint32_t stride;
    uint32_t count;
} CSKGpuBeamQueries;

static inline void cskGpuBeamQueriesInit(CSKGpuBeamQueries* q) {
    memset(q, 0, sizeof(*q));
    q->size = sizeof(*q);
}

typedef struct CSKGpuPairsImpl* CSKGpuPairs;

/* A batch's pairs in device memory: a query's index, then a deposit's or beam's in the map's
   data, in no order. */
typedef struct CSKGpuPairsData {
    const uint32_t* pairs;
    uint32_t count;
} CSKGpuPairsData;

/* A GPU buffer for found pairs, `capacity` at first, grown by finds; 8 B a pair. */
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice device, uint32_t capacity) CSK_NOEXCEPT;
CSK_API void cskRetainGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
/* The last batch's, valid until the next find. */
CSK_API bool cskGpuPairsGetData(CSKGpuPairs pairs, CSKGpuPairsData* data) CSK_NOEXCEPT;

/* GPU. Every (query, deposit) pair csk::gather visits under the Uniform kernel, in batches of
   consecutive queries [first, last) as the buffer and memory allow: use(user, first, last) reads
   each batch with pairs, in device work it queues on the stream. A batch whose pairs outgrow the
   buffer grows it and is searched again; one the memory refuses is halved, and the pairs keep
   the smaller batch. NONE walks the kd tree; an IAS or GAS uses the library's OptiX module, which
   for a PerQuery map builds a GAS over each batch's query balls and traces the deposits. */
CSK_API bool cskPhotonMapFindPairs(CSKPhotonMap map, const CSKGpuQueries* queries,
                                   CSKGpuPairs pairs, CSKRangeFunction use,
                                   void* user) CSK_NOEXCEPT;
/* GPU. As cskPhotonMapFindPairs, for every (query, beam) pair cskBeamMapGather visits. */
CSK_API bool cskBeamMapFindPairs(CSKBeamMap map, const CSKGpuBeamQueries* queries,
                                 CSKGpuPairs pairs, CSKRangeFunction use, void* user) CSK_NOEXCEPT;

/* A deposit's energy for a pick: the sum over c < channels (1 to 4) of coeffs[c] times the float
   `offset` + 4c bytes into its record. */
typedef struct CSKRecordEnergy {
    uint32_t offset;
    uint32_t channels;
    float coeffs[4];
} CSKRecordEnergy;

/* A pick's arrays in the map's device's memory, `stride` bytes apart (0: the item's size), every
   pointer and stride a multiple of 4. */
typedef struct CSKGpuPickDesc {
    uint32_t size;
    /* UNIFORM (the default): CK20 6.1's CDF and credits under a box kernel. CONE picks in
       proportion to the cone's estimate: less efficient than UNIFORM in two hosts (0.92x over
       six scenes, 0.95x over nine). */
    CSKKernel kernel;
    CSKRecordEnergy energy;
    const float* u; /* each query's uniform in [0, 1) */
    uint32_t u_stride;
    uint32_t* index; /* out: the deposit picked, or 0xFFFFFFFF */
    uint32_t index_stride;
    float* scale; /* out: its scale (csk::Picked), 0 with none */
    uint32_t scale_stride;
    /* Visibility [CK20 5]: with credit and a guide, each query credits each deposit within its
       own radius `credit` times its weight there, to the Surface cell named by the uint32_t
       `guide_offset` bytes into its record. NULL: no credits. */
    const float* credit;
    uint32_t credit_stride;
    uint32_t guide_offset;
    /* NULL, or a count in device memory: queries from *count on pick nothing. */
    const uint32_t* count;
} CSKGpuPickDesc;

static inline void cskGpuPickDescInit(CSKGpuPickDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->kernel = CSK_KERNEL_UNIFORM;
}

typedef struct CSKGuideImpl* CSKGuide;

/* GPU. For each query, csk::pick's one deposit, in proportion to the kernel at its clipped
   radius times its energy and time kernel [CK20 6.1], with the scale that turns its flux into
   the estimate; with credits, the visibility of every deposit within its own radius. Queued
   without waiting, but a map's first OptiX pick makes its pipeline and waits. A non-empty
   PerQuery map picks under NONE only, and any PerQuery map without credits: its deposits have no
   radius of their own. Any thread; picks in one map may overlap. The map, guide and arrays must
   stay until the work is done. */
CSK_API bool cskPhotonMapPick(CSKPhotonMap map, const CSKGpuQueries* queries,
                              const CSKGpuPickDesc* desc, CSKGuide guide) CSK_NOEXCEPT;

/* -------------------------------------------------------------- cull masks */

/* Photon culling [Kern et al. 2023 sec. 3.7]: 2^22 hash cells, a bit each, marked around the
   points where photons will be collected, so a pass keeps only those a lookup can find (cull.h).
   The estimate is unchanged only for radii the stored set does not set (PerQuery, Global,
   Deposited), never for Knn. 512 KiB against the budget, in the device's memory. */
typedef struct CSKCullMaskImpl* CSKCullMask;

/* What csk::CullMaskView reads, valid while the mask lives. */
typedef struct CSKCullMaskData {
    uint32_t* bits; /* 2^22, set by relaxed atomic ORs */
    float inv_cell; /* 1 / the cells' edge */
} CSKCullMaskData;

/* Cells of edge 2 x radius, for lookups of radius up to `radius` (finite, > 0); none marked.
   On a GPU device it syncs. */
CSK_API CSKCullMask cskNewCullMask(CSKDevice device, float radius) CSK_NOEXCEPT;
CSK_API void cskRetainCullMask(CSKCullMask mask) CSK_NOEXCEPT;
CSK_API void cskReleaseCullMask(CSKCullMask mask) CSK_NOEXCEPT;
/* Unmarks every cell, between passes; on a GPU device, queued on its stream. */
CSK_API bool cskCullMaskClear(CSKCullMask mask) CSK_NOEXCEPT;
CSK_API bool cskCullMaskGetData(CSKCullMask mask, CSKCullMaskData* data) CSK_NOEXCEPT;

/* ------------------------------------------------------------------ guides */

typedef enum CSKGuideKind { CSK_GUIDE_POWER = 0, CSK_GUIDE_PAIRS } CSKGuideKind;

typedef struct CSKEmitter {
    uint32_t light;    /* the host's id */
    uint32_t infinite; /* nonzero for an infinite light */
} CSKEmitter;

/* A caster of infinite radius is the whole sphere around each light. The host samples its
   pairs' photons as Power's, its own emission sampling taking the sample's u_dir, and divides by
   the sample's density in place of Power's pmf: each tile is a histogram over the light's own
   sampling domain [FG+ 4.1], so no photon leaves where the light does not emit. Its footprint
   [CK20 eq. 5] is 1 / sqrt(pi x density x the host's pdf), per solid angle a cone_spread, per
   area (an infinite light's point) a cone_radius. With id 0xFFFFFFFF (csk::kNone) as the only
   caster and each light's power as its weight, the guide needs no casters and its first pass
   is Power's: a Pairs desc with no casters (csk::GuideDesc::caster_free). */
typedef struct CSKCaster {
    uint32_t id; /* the host's id, which a Pairs photon's first hit must be; 0xFFFFFFFF: any, for
                    the only caster, as an infinite radius is */
    float center[3];
    float radius; /* >= 0, or INFINITY for the only caster */
} CSKCaster;

typedef struct CSKGuideDesc {
    uint32_t size;
    CSKGuideKind kind;
    const CSKEmitter* emitters; /* NULL: emitter e is light e, not infinite */
    uint32_t n_emitters;
    const CSKCaster* casters; /* Pairs */
    /* Pairs; 0, with casters NULL: one caster of id 0xFFFFFFFF and infinite radius, the guide
       without casters */
    uint32_t n_casters;
    /* Pairs: a prior weight per (emitter, caster), emitter-major, e.g. from
       csk::guide::ck20_prior; a pair whose share is 0 in float is left out of
       CSKGuideData.pairs. Power: a power per emitter. Finite, >= 0, not all 0. */
    const float* weights;
    uint32_t tile_res; /* Pairs: a pair's tile is tile_res^2 cells; 0: 16 */
} CSKGuideDesc;

static inline void cskGuideDescInit(CSKGuideDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

/* csk::guide::Pair */
typedef struct CSKGuidePair {
    uint32_t light;
    uint32_t target;
    float center[3];
    float radius;
    float prior;
    uint32_t infinite;
} CSKGuidePair;

/* What csk::guide::GuideView and FeedbackView read, in the guide's device's memory, valid until
   the next build, update, reset or upload. */
typedef struct CSKGuideData {
    CSKGuideKind kind;
    const CSKGuidePair* pairs;
    uint32_t n_pairs;
    uint32_t cells; /* per pair */
    const float* table_func;
    const float* table_cdf;
    const float* table_row_int;
    const float* table_marg_cdf;
    float table_marg_int;
    int32_t table_nu;
    int32_t table_nv;
    const float* power;
    const float* power_cdf;
    float power_int;
    const uint32_t* lights;
    const uint8_t* infinite;
    uint32_t n_lights;
    /* n_feedback cells each, credited with relaxed atomic adds that stop at 2^64 - 1
       (csk::guide::credit, cskGuideCollect), so a sum does not depend on its order */
    uint64_t* feedback_surface;
    uint64_t* feedback_beam;
    uint32_t n_feedback;
    /* 0 at first; every build, update and reset takes a larger one that no other guide or map
       has had, until their shared count wraps at 2^32. On a GPU device an emission upload takes
       from's; a guide without an emission (a failed build, update, reset or emission upload)
       has 0. */
    uint32_t generation;
} CSKGuideData;

typedef enum CSKChannel { CSK_CHANNEL_SURFACE = 0, CSK_CHANNEL_BEAM } CSKChannel;

CSK_API CSKGuide cskNewGuide(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskRetainGuide(CSKGuide guide) CSK_NOEXCEPT;
CSK_API void cskReleaseGuide(CSKGuide guide) CSK_NOEXCEPT;

/* Every call first empties the guide, so a refused or failed build leaves it empty and
   returns false with the error set. Pairs whose cells would exceed the memory budget are
   refused, and the host falls back to Power. desc's arrays are host memory. On a GPU
   device it syncs; the table of priors is the CPU's bit for bit. */
CSK_API bool cskGuideBuild(CSKGuide guide, const CSKGuideDesc* desc) CSK_NOEXCEPT;
/* Before photon pass k >= 1: folds every credit so far into the table [CK20 eqs. 6-7],
   blending in the prior by t = 1 / (k + 1). Power learns nothing: no change, not even to the
   generation. On a GPU device it folds the feedback tables after the stream's queued work, then
   zeroes them and syncs; the table is the CPU's fold but for one sum's order, in its last bits.
   There, without an emission, or a Pairs guide without visibility and feedback tables of its
   cells, it is refused with CSK_ERROR_INVALID_OPERATION, changing nothing; a failed update
   leaves no emission. */
CSK_API bool cskGuideUpdate(CSKGuide guide, uint32_t pass) CSK_NOEXCEPT;
/* Forgets what was learned; on a GPU device it syncs, refused and failing as Update. */
CSK_API bool cskGuideReset(CSKGuide guide) CSK_NOEXCEPT;
CSK_API bool cskGuideGetData(CSKGuide guide, CSKGuideData* data) CSK_NOEXCEPT;

/* GPU guides. A call the guide's device cannot do fails with CSK_ERROR_INVALID_OPERATION. from
   and into must be CPU devices' guides, else CSK_ERROR_INVALID_ARGUMENT. Upload's parts: */
#define CSK_GPU_GUIDE_EMISSION 1u /* what csk::guide::sample and aim read */
#define CSK_GPU_GUIDE_FEEDBACK 2u /* the cells csk::guide::credit adds to, a table a channel */
/* With the emission, a Pairs guide's visibility [CK20 eq. 6], for Update: 16 B a cell and the
   fold's scratch */
#define CSK_GPU_GUIDE_VISIBILITY 4u

/* Copies `parts` of a CPU guide to a GPU guide, and syncs. The emission is copied when from's
   generation is not the one copied last; the feedback tables are allocated and zeroed when
   from's n_feedback is not theirs, with a host copy of both for Collect, which the device's
   parent, if any, accounts for; after a build or reset of from that keeps the count,
   Discard drops the credits made before it. The visibility goes with the emission, or alone
   where the copy has from's emission and none; an emission copied without it drops the copy's.
   With nothing to copy, no CUDA call. A failed upload leaves the parts it was copying empty. */
CSK_API bool cskGuideUpload(CSKGuide guide, CSKGuide from, uint32_t parts) CSK_NOEXCEPT;
/* Adds a GPU guide's feedback tables of `channels`, a set of 1u << CSKChannel, to a CPU guide
   with their cell count, and zeroes them, after the stream's queued work, and syncs; credits
   from other work are the host's to order around it. Any thread, during rendering too. With no
   tables or channels, no CUDA call. Other cells than into's: CSK_ERROR_INVALID_ARGUMENT, nothing
   changed. A built guide's first collect makes the host copy (Upload's), CSK_ERROR_OUT_OF_MEMORY
   changing nothing. On CSK_ERROR_DEVICE the credits may be lost. */
CSK_API bool cskGuideCollect(CSKGuide guide, CSKGuide into, uint32_t channels) CSK_NOEXCEPT;
/* Zeroes a GPU guide's feedback tables on the stream, adding nothing (a restart's); no sync. */
CSK_API bool cskGuideDiscard(CSKGuide guide) CSK_NOEXCEPT;

CSK_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif
