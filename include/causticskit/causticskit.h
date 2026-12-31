/* CausticsKit runtime: the C ABI (C99). It covers builds, guide learning, memory, errors and
   threads. Lookups, warps and MIS are in the core's C++ headers (core.h). Every object keeps
   its device alive and reports its errors on that device.

   Each type works on a CPU or a GPU device. A call that the object's device cannot do fails
   with CSK_ERROR_INVALID_OPERATION. CUDA and OptiX types cross as integers and pointers, so
   this header includes no CUDA or OptiX header. In a build without CAUSTICSKIT_ENABLE_GPU,
   cskNewGpuDevice fails with CSK_ERROR_UNSUPPORTED.

   Threads: appends, credits and lookups may come from any thread during rendering. Builds,
   clears, updates and resets run between passes. Calls on one GPU object must not overlap.
   The runtime's CPU tasks run with flush-to-zero and denormals-are-zero. Lookups run in the
   calling thread's floating-point mode.

   GPU: a call makes the device's CUDA context current, restores the thread's context on
   return and queues its work on the device's stream. A pending CUDA error that is not the
   library's fails the call with CSK_ERROR_DEVICE and is left to its owner, but a release
   still frees. Uploads, copies, builds, collects, compacts, downloads and finds wait for the
   stream. Clears, discards and Get calls do not. */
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
    CSK_ERROR_UNSUPPORTED,       /* not in this build, or a combination not offered */
    CSK_ERROR_VERSION_MISMATCH,  /* the host's view layout or OptiX ABI is not the library's */
    CSK_ERROR_DEVICE             /* a CUDA or OptiX call failed; the message names it */
} CSKError;

typedef enum CSKSeverity { CSK_SEVERITY_ERROR = 0, CSK_SEVERITY_WARNING } CSKSeverity;

/* The callbacks may run concurrently on any thread and must not throw. */
typedef void (*CSKErrorFunction)(void* user, CSKError code, CSKSeverity severity,
                                 const char* message);
/* A memory monitor like Embree's: called with bytes > 0 before an allocation (post = false)
   and with bytes < 0 after a release (post = true). Returning false refuses the allocation. */
typedef bool (*CSKMemoryFunction)(void* user, int64_t bytes, bool post);
/* A host task system: it runs task(task_user, i) for every i < count, on any threads, and
   returns when all have run. The runtime does not depend on the order. */
typedef void (*CSKTaskFunction)(void* task_user, uint32_t index);
typedef void (*CSKDispatchFunction)(void* user, uint32_t count, CSKTaskFunction task,
                                    void* task_user);
/* The host's work on photons [first, last) of a run, or on queries [first, last) of a find. */
typedef void (*CSKRangeFunction)(void* user, uint64_t first, uint64_t last);

/* ----------------------------------------------------------------- devices */

typedef struct CSKDeviceImpl* CSKDevice;

/* The library picks the budget. CPU: the physical RAM, or 1 GiB if it cannot be read. GPU: the
   free device memory less 225 MiB, plus what the device already holds, so a host makes its own
   large device allocations before it creates the device. With no more than 225 MiB free, the
   call fails with CSK_ERROR_OUT_OF_MEMORY. 225 MiB is TensorFlow's MinSystemMemory below 2 GiB
   free (core/common_runtime/gpu/gpu_device.cc), used here at any size. */
#define CSK_MEMORY_BUDGET_AUTO INT64_C(-1)

typedef struct CSKDeviceDesc {
    uint32_t size;         /* sizeof(CSKDeviceDesc), which cskDeviceDescInit sets */
    uint32_t view_version; /* CSK_VIEW_VERSION */
    uint32_t threads;      /* the most workers of the default backend, up to INT_MAX; 0: all */
    /* CSK_MEMORY_BUDGET_AUTO (the default), 0 for unlimited, or bytes */
    int64_t memory_budget;
    CSKErrorFunction error;
    void* error_user;
    CSKMemoryFunction memory;
    void* memory_user;
    /* NULL: the default backend. A beam map's BVH build runs on Embree's tasking either way.
       To limit its threads, pass an rtc_device made with "threads=N" (CSKBeamMapDesc). */
    CSKDispatchFunction dispatch;
    void* dispatch_user;
} CSKDeviceDesc;

static inline void cskDeviceDescInit(CSKDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = CSK_VIEW_VERSION;
    d->memory_budget = CSK_MEMORY_BUDGET_AUTO;
}

/* The host's allocator of device memory. alloc returns `bytes` aligned to `alignment` (a power
   of two, at most 128) on the device's context, which is current, or NULL to refuse. free gets
   each pointer back with its bytes and alignment once the work that uses it is queued on
   `stream`. The host must not reuse the memory before that work has run (as cudaFreeAsync). */
typedef void* (*CSKGpuAllocFunction)(void* user, void* stream, size_t bytes, size_t alignment);
typedef void (*CSKGpuFreeFunction)(void* user, void* stream, void* ptr, size_t bytes,
                                   size_t alignment);

typedef struct CSKGpuDeviceDesc {
    uint32_t size;
    uint32_t view_version; /* CSK_VIEW_VERSION */
    int32_t cuda_device;   /* the device ordinal, as cudaSetDevice takes it */
    void* cuda_context;    /* a CUcontext on cuda_device, or NULL for its primary context */
    void* stream;          /* a cudaStream_t of that context, or NULL for its legacy stream */
    /* An OptixDeviceContext on that context, or NULL. With a context, also set the host's
       function table (&OPTIX_FUNCTION_TABLE_SYMBOL) and its OPTIX_ABI_VERSION, which must be
       the runtime's. csk::GpuDeviceDesc fills both. */
    void* optix_context;
    const void* optix_function_table;
    uint32_t optix_abi_version;
    int64_t memory_budget;  /* as CSKDeviceDesc.memory_budget */
    CSKErrorFunction error; /* NULL: the parent's function, if there is a parent */
    void* error_user;
    CSKGpuAllocFunction alloc; /* set both or neither; NULL: cudaMalloc and cudaFree */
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

/* NULL on failure: the error goes to desc->error and is kept for cskDeviceGetError(NULL). */
CSK_API CSKDevice cskNewDevice(const CSKDeviceDesc* desc) CSK_NOEXCEPT;
/* A device on one CUDA device. It keeps `parent`, a CPU device or NULL, alive and charges its
   host copies to it. The desc's CUDA and OptiX objects stay the host's and must outlive it. */
CSK_API CSKDevice cskNewGpuDevice(CSKDevice parent, const CSKGpuDeviceDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainDevice(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskReleaseDevice(CSKDevice device) CSK_NOEXCEPT;

/* Returns the calling thread's first error on the device since its last call, and clears it.
   The message is valid until the thread's next call on the device. With a NULL device, it
   returns the error of the thread's last failed device creation (as in Embree). */
CSK_API CSKError cskDeviceGetError(CSKDevice device, const char** message) CSK_NOEXCEPT;

/* Whether this build has a feature: "beams", "gpu", "tbb". */
CSK_API bool cskDeviceSupports(CSKDevice device, const char* feature) CSK_NOEXCEPT;

/* Sets the budget, as CSKDeviceDesc.memory_budget. Any thread may call it. It applies to later
   reservations: memory already held stays held. */
CSK_API bool cskDeviceSetMemoryBudget(CSKDevice device, int64_t bytes) CSK_NOEXCEPT;

/* Reads a counter by name: "memory.bytes", "memory.budget" (0: unlimited), and these totals
   over the device's life: "device.dispatches", "deposits.failed", "photon_map.deposits",
   "beam_map.beams", "beam_map.pieces", "beam_map.build_seconds", "guide.build_seconds",
   "photon_map.build_seconds" and its phases "photon_map.<phase>_seconds" (take, sort, payload,
   tree, radius, refit). Returns false for any other name. */
CSK_API bool cskDeviceGetStat(CSKDevice device, const char* name, double* value) CSK_NOEXCEPT;

/* ----------------------------------------------------------------- records */

/* A deposit as a store keeps it (csk::PhotonHeader). The host sets pos, host_bits and radius
   (for the Deposited policy, or the clip radius when the deposits serve as queries,
   CSKGpuQueries.r). The build sets the rest. */
typedef struct CSKPhotonHeader {
    float pos[3];
    float radius;
    uint16_t csk_reserved[3];
    uint16_t host_bits;
} CSKPhotonHeader;

/* A photon of a map (csk::PhotonBall), aligned to 16 bytes: the position and the kernel
   radius, which is +inf in a PerQuery map. */
typedef struct CSKPhotonBall {
    float pos[3];
    float radius;
} CSKPhotonBall;

/* A subtree of a map's tree, and an inner node (csk::PhotonBox and PhotonNode), aligned to 16
   bytes: the box of the photons' positions, their largest radius and a word for the library. */
typedef struct CSKPhotonBox {
    float lo[3];
    float radius;
    float hi[3];
    uint32_t csk_word;
} CSKPhotonBox;
typedef struct CSKPhotonNode {
    CSKPhotonBox side[2];
} CSKPhotonNode;

/* A beam segment and its kernel's width (csk::beam::Header). cskBeamMapBuild fails unless
   radius and cone_slope are >= 0 and the kernel's box lies within +-1.844e18 (Embree's range). */
typedef struct CSKBeamHeader {
    float p0[3];
    float p1[3];
    float radius; /* the kernel's width at p0 */
    uint16_t csk_reserved;
    uint16_t host_bits;
    float cone_slope; /* the growth of the width per unit of length along the beam */
} CSKBeamHeader;

/* csk::beam::PixelFootprint: no beam is narrower than `width` plus `angle` times its distance
   from `eye`. 0 for both means no footprint. */
typedef struct CSKPixelFootprint {
    float eye[3];
    float angle; /* of a perspective camera's pixel */
    float width; /* of an orthographic camera's pixel */
} CSKPixelFootprint;

/* The path time of a timed deposit and the half width of its time kernel, as fractions of
   the shutter (csk::PhotonTime). h = 1 is the whole shutter. For a photon, the host leaves h
   below 1 if the path met something that moves, and the build then sets h. A beam's h is kept
   as given (outside (0, 1): the whole shutter), e.g. csk::radius::global(h0, alpha, pass, 2)
   with the radius global(r0, alpha, pass, 2) [Mar19 eq. 18, sec. 5: beta_R = beta_T = 1/2]. */
typedef struct CSKPhotonTime {
    float t;
    float h;
} CSKPhotonTime;

/* ---------------------------------------------------------------- deposits */

/* A store of photon deposits (CSKPhotonDeposits) or beams (CSKBeamDeposits). On the CPU,
   threads append to blocks, which a build takes in block order. On a GPU, device code fills a
   wave's slots and Compact appends them. A map's build takes the deposits out of the store. */
typedef struct CSKDepositsDesc {
    uint32_t size;
    uint32_t record_bytes; /* the host's payload per deposit; 0 for none */
    bool timed;            /* every deposit has a CSKPhotonTime */
    /* The most deposits (a GPU store: at most 2^32 - 1; a build takes at most 2^27 photons),
       or 0 for a default. CPU: the free budget over 3 x (header + record_bytes + 8 if timed)
       bytes, the peak of a deposit with its build. GPU: `slots`. A GPU beam store grows past it. */
    int64_t capacity;
    uint32_t slots; /* GPU: the slots of a wave, 1 to INT_MAX; a beam store grows them */
} CSKDepositsDesc;

static inline void cskDepositsDescInit(CSKDepositsDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

typedef struct CSKPhotonDepositsImpl* CSKPhotonDeposits;
typedef struct CSKBeamDepositsImpl* CSKBeamDeposits;

/* A NULL desc means the defaults of cskDepositsDescInit. */
CSK_API CSKPhotonDeposits cskNewPhotonDeposits(CSKDevice device,
                                               const CSKDepositsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainPhotonDeposits(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskReleasePhotonDeposits(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API CSKBeamDeposits cskNewBeamDeposits(CSKDevice device,
                                           const CSKDepositsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainBeamDeposits(CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskReleaseBeamDeposits(CSKBeamDeposits deposits) CSK_NOEXCEPT;

/* CPU. Appends n headers, n records and, for a timed store, n times to block `block`. Any
   thread may call it, one thread at a time per block. A deposit with a non-finite position
   (for a beam, either end), t or h is dropped. Past the capacity or the budget, the store
   fails as a whole: the call returns false with the error, and every later append returns
   false without an error until a build or Clear empties the store. */
CSK_API bool cskPhotonDepositsAppend(CSKPhotonDeposits deposits, uint32_t block,
                                     const CSKPhotonHeader* headers, const void* records,
                                     const CSKPhotonTime* times, uint32_t n) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsAppend(CSKBeamDeposits deposits, uint32_t block,
                                   const CSKBeamHeader* headers, const void* records,
                                   const CSKPhotonTime* times, uint32_t n) CSK_NOEXCEPT;

/* Empties the store and clears its failure. On a GPU it also zeroes the slots' flags and
   drops a wave's appends. */
CSK_API bool cskPhotonDepositsClear(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsClear(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* The number of deposits held. After CSK_ERROR_CAPACITY a host retries with n x capacity /
   offered photons, so the host counts the deposits it offered. */
CSK_API int64_t cskPhotonDepositsGetCount(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API int64_t cskBeamDepositsGetCount(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* The capacity from the desc, or the derived or grown capacity. INT64_MAX if unlimited. */
CSK_API int64_t cskPhotonDepositsGetCapacity(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API int64_t cskBeamDepositsGetCapacity(CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskPhotonDepositsHasFailed(CSKPhotonDeposits deposits) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsHasFailed(CSKBeamDeposits deposits) CSK_NOEXCEPT;

/* GPU. Where device code leaves a wave's deposits (csk::PhotonSlots): it writes the header,
   record and time of slot i, then stored[i] = 1. Device pointers, valid until the store's
   release. */
typedef struct CSKGpuPhotonSlots {
    CSKPhotonHeader* headers;
    void* records;        /* NULL without records */
    CSKPhotonTime* times; /* NULL unless the store is timed */
    uint8_t* stored;
    uint32_t n;
} CSKGpuPhotonSlots;

/* GPU. Where device code appends a wave's beams (csk::BeamSlots): a beam takes slot
   i = (*count)++ if i < n, and keys[i] sets its place in the store. Device pointers, valid
   until a Compact grows the slots. */
typedef struct CSKGpuBeamSlots {
    CSKBeamHeader* headers;
    void* records;
    CSKPhotonTime* times;
    uint64_t* keys;
    uint64_t* count; /* the wave's appends, which may exceed n */
    uint32_t n;
} CSKGpuBeamSlots;

/* Arrays of deposits or beams in device memory: those of a GPU store (GetArrays), or the
   host's own for a map's BuildArrays. */
typedef struct CSKGpuPhotonArrays {
    uint32_t size;
    const CSKPhotonHeader* headers;
    const void* records;        /* NULL without records */
    const CSKPhotonTime* times; /* NULL unless timed */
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

static inline void cskGpuPhotonArraysInit(CSKGpuPhotonArrays* a) {
    memset(a, 0, sizeof(*a));
    a->size = sizeof(*a);
}

static inline void cskGpuBeamArraysInit(CSKGpuBeamArrays* a) {
    memset(a, 0, sizeof(*a));
    a->size = sizeof(*a);
}

CSK_API bool cskPhotonDepositsGetSlots(CSKPhotonDeposits deposits,
                                       CSKGpuPhotonSlots* slots) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsGetSlots(CSKBeamDeposits deposits, CSKGpuBeamSlots* slots) CSK_NOEXCEPT;
/* GPU. Appends the stored slots among [0, count) that have a finite position, t and h, in slot
   order, and zeroes their flags. Past the capacity the store fails as a whole, as in Append. */
CSK_API bool cskPhotonDepositsCompact(CSKPhotonDeposits deposits, uint32_t count) CSK_NOEXCEPT;
/* GPU. Appends the wave's beams in key order, growing the store. If the wave outgrew its
   slots, none of it is kept: the slots grow and the call fails with CSK_ERROR_CAPACITY (a
   warning). The host then takes the slots again and repeats the wave. */
CSK_API bool cskBeamDepositsCompact(CSKBeamDeposits deposits) CSK_NOEXCEPT;
/* GPU. The store's arrays, valid until the next Compact, Download, Clear or build. */
CSK_API bool cskPhotonDepositsGetArrays(CSKPhotonDeposits deposits,
                                        CSKGpuPhotonArrays* arrays) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsGetArrays(CSKBeamDeposits deposits,
                                      CSKGpuBeamArrays* arrays) CSK_NOEXCEPT;
/* GPU. Appends the store to block `block` of `into`, a CPU store with the same record_bytes
   and timing, then empties the store. The host copy is charged to the device's parent. A
   failed copy keeps the store for a retry, but deposits that `into` refuses are dropped. */
CSK_API bool cskPhotonDepositsDownload(CSKPhotonDeposits deposits, CSKPhotonDeposits into,
                                       uint32_t block) CSK_NOEXCEPT;
CSK_API bool cskBeamDepositsDownload(CSKBeamDeposits deposits, CSKBeamDeposits into,
                                     uint32_t block) CSK_NOEXCEPT;

/* ------------------------------------------------------------- photon maps */

/* Knn: a deposit with fewer than knn others within max_radius gets max_radius. The default,
   FLT_MAX, is no cap (such a deposit gets +inf): no source; tested about as efficient as the
   cap of [Jen01c 5.2.3], which needs display units, and as Mitsuba 0.6's cap or more. A cap
   prunes the search [Jen01c 2.3.4] and keeps the quality in dim regions [CJ02 7.1].
   Deposited: a radius of 0 is never found, and a NaN or negative radius fails the build. An
   infinite radius is found by every query with a finite r > 0. */
typedef enum CSKRadiusPolicy {
    CSK_RADIUS_KNN = 0,   /* distance to the knn-th nearest deposit, at most max_radius */
    CSK_RADIUS_GLOBAL,    /* csk::radius::global(r0, alpha, pass, dims) for every deposit */
    CSK_RADIUS_PER_QUERY, /* +inf: the radius is each query's, which must be finite and > 0;
                             a gather, pick or find with another radius returns nothing */
    CSK_RADIUS_DEPOSITED  /* the radius the host wrote at the deposit */
} CSKRadiusPolicy;

typedef struct CSKRadiusDesc {
    uint32_t size;
    CSKRadiusPolicy policy;
    uint32_t knn;     /* Knn: k >= 1; default 16, the photons merged per lookup in [CK20 7.1] */
    float max_radius; /* Knn: the cap, > 0; also the cap of the time search */
    float r0;         /* Global: the radius of pass 0, finite and > 0 */
    float alpha;      /* Global: in (0, 1]; default 2/3 */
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

/* The values of Embree's RTCBuildQuality. On a GPU they select OptiX's PREFER_FAST_BUILD, no
   preference or PREFER_FAST_TRACE. */
typedef enum CSKBuildQuality {
    CSK_BUILD_QUALITY_LOW = 0,
    CSK_BUILD_QUALITY_MEDIUM,
    CSK_BUILD_QUALITY_HIGH
} CSKBuildQuality;

/* The acceleration structure of a GPU map. NONE: arrays for the core's own walk, the only
   choice without an OptiX context. GAS: an OptiX GAS for the host's own instances. IAS: an
   instance structure with the desc's sbt_offset and visibility_mask, which the library's own
   finds and picks ignore (a find over an instanced beam map keeps sbt_offset + 1 SBT records).
   A photon map's IAS holds one instance of its GAS. A beam map's IAS holds a unit box per
   piece, or one instance of the pieces' GAS if the pieces exceed OptiX's instance limit or
   visibility_mask is 0.
   Defaults: NONE for a photon map (no source; tested at least as fast as an IAS), IAS for a
   beam map (tested about as fast as NONE). */
typedef enum CSKGpuAccel {
    CSK_GPU_ACCEL_IAS = 0,
    CSK_GPU_ACCEL_GAS,
    CSK_GPU_ACCEL_NONE
} CSKGpuAccel;

/* The default geometry_flags: REQUIRE_SINGLE_ANYHIT_CALL, which the library's lookups need. */
#define CSK_GPU_GEOMETRY_FLAGS_DEFAULT 0xFFFFFFFFu

typedef struct CSKGpuAccelDesc {
    CSKGpuAccel accel;
    uint32_t sbt_offset;      /* IAS */
    uint32_t visibility_mask; /* IAS */
    uint32_t geometry_flags;  /* OptixGeometryFlags of the GAS's input */
    bool compact;             /* compact the structure after the build if that is smaller */
} CSKGpuAccelDesc;

/* A field that the map's device does not use is ignored. */
typedef struct CSKPhotonMapDesc {
    uint32_t size;
    /* CPU map: a GPU device that finds the Knn radii for knn <= 64, or NULL for the CPU. The
       map keeps the device alive, so its CUDA objects must outlive the map. The radii are the
       CPU's bit for bit, except where a squared distance is subnormal. If the GPU search
       fails, the error is reported as a warning and the CPU finds the radii. */
    CSKDevice knn_device;
    CSKBuildQuality build_quality; /* GPU; default HIGH */
    CSKGpuAccelDesc gpu;
} CSKPhotonMapDesc;

static inline void cskPhotonMapDescInit(CSKPhotonMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->build_quality = CSK_BUILD_QUALITY_HIGH;
    d->gpu.accel = CSK_GPU_ACCEL_NONE;
    d->gpu.visibility_mask = 0xFF;
    d->gpu.geometry_flags = CSK_GPU_GEOMETRY_FLAGS_DEFAULT;
    d->gpu.compact = true;
}

typedef struct CSKPhotonMapImpl* CSKPhotonMap;

/* What the core's PhotonMapView (balls to root) and the csk::optix programs (photons, handle)
   read. The pointers are in the memory of the map's device and valid until the map's next
   build, upload, copy, download into it, or clear. */
typedef struct CSKPhotonMapData {
    /* `count` photons, the host's records and bits in the same order, and the photons' tree.
       With an IAS or GAS they are NULL and root is empty. */
    const CSKPhotonBall* balls;
    const void* records;
    const uint16_t* host_bits;
    const CSKPhotonNode* nodes; /* node_count nodes */
    CSKPhotonBox root;
    /* IAS or GAS: `count` photons (csk::optix::Photon<R>), each a record followed by its
       header at the next multiple of 4 bytes. Otherwise NULL. */
    const void* photons;
    const CSKPhotonTime* times; /* NULL unless timed */
    uint32_t count;
    uint32_t node_count;
    uint32_t record_bytes;
    /* 0 at first. A build, and a clear of a CPU map, take a value that no other map or guide
       has had. An upload, download or copy takes the source map's. A GPU map's clear sets 0. */
    uint32_t generation;
    CSKRadiusPolicy policy; /* of the last build, or of the copied map */
    uint64_t handle; /* the OptixTraversableHandle; 0 with NONE or PerQuery, on the CPU or empty */
} CSKPhotonMapData;

/* A NULL desc means the defaults of cskPhotonMapDescInit. */
CSK_API CSKPhotonMap cskNewPhotonMap(CSKDevice device, const CSKPhotonMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainPhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;
CSK_API void cskReleasePhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;

/* Builds the map from a store of the map's device and takes the store's deposits. Every build
   first empties the map, so a refused or failed build leaves it empty. The map keeps its
   memory for the next build (a GPU map at most its photon array's). A failed build frees it,
   as Clear does. A failed store fails the build with the store's error and is emptied.
   Refused arguments leave the store unchanged: timed deposits need Knn (CSK_ERROR_UNSUPPORTED)
   and a GPU build takes a knn of at most 64. A PerQuery map with an IAS or GAS has no
   structure (FindPairs boxes the queries instead). A map's tree (on the CPU, with NONE or for
   Knn) holds at most 2^27 photons. After CSK_ERROR_CAPACITY or CSK_ERROR_OUT_OF_MEMORY a host
   retries with fewer photons, as cskPhotonMapRunPasses does. */
CSK_API bool cskPhotonMapBuild(CSKPhotonMap map, CSKPhotonDeposits deposits,
                               const CSKRadiusDesc* radius) CSK_NOEXCEPT;

/* Traces photons [0, count) in as many builds as the store's capacity and the memory allow.
   For each range [first, last), in order: the map and the store are emptied,
   trace(user, first, last) deposits the range (on a GPU it queues the waves and compacts
   them), the map is built and use(user, first, last) reads it. A build that runs out of room
   is retried over the first half of its range, and the store keeps the smaller range for
   later runs. A Knn run is one build and is not retried. The functions run on the calling
   thread (on a GPU with the map's context current) and must not throw. */
CSK_API bool cskPhotonMapRunPasses(CSKPhotonMap map, CSKPhotonDeposits deposits,
                                   const CSKRadiusDesc* radius, uint64_t count,
                                   CSKRangeFunction trace, CSKRangeFunction use,
                                   void* user) CSK_NOEXCEPT;

/* Empties the map and frees its memory. A GPU map keeps the pipeline of its picks. */
CSK_API void cskPhotonMapClear(CSKPhotonMap map) CSK_NOEXCEPT;
CSK_API bool cskPhotonMapGetData(CSKPhotonMap map, CSKPhotonMapData* data) CSK_NOEXCEPT;

/* GPU. As Build, but copies the host's own arrays, which are in the map's device memory. */
CSK_API bool cskPhotonMapBuildArrays(CSKPhotonMap map, const CSKGpuPhotonArrays* arrays,
                                     const CSKRadiusDesc* radius) CSK_NOEXCEPT;
/* GPU. Copies a CPU map, in its order, and builds an IAS or GAS over the photons' balls (none
   for PerQuery, as in Build). Does nothing if the map already has the CPU map's generation.
   The CPU map must not change during the call. */
CSK_API bool cskPhotonMapUpload(CSKPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* GPU. Copies the map into a CPU map, as a CPU build would hold it, with the same generation. */
CSK_API bool cskPhotonMapDownload(CSKPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* GPU. Copies another GPU map, which may be on another GPU device (by unified addressing). A
   failure on the device of `from` leaves both maps unchanged. */
CSK_API bool cskPhotonMapCopyFrom(CSKPhotonMap map, CSKPhotonMap from) CSK_NOEXCEPT;

typedef enum CSKKernel { CSK_KERNEL_CONE = 0, CSK_KERNEL_UNIFORM } CSKKernel;

/* --------------------------------------------------------------- beam maps */

/* A field that the map's device does not use is ignored. */
typedef struct CSKBeamMapDesc {
    uint32_t size;
    CSKBuildQuality build_quality;     /* of the BVH; default HIGH; on a GPU, OptiX's preference */
    CSKPixelFootprint pixel_footprint; /* for the beams' widths (csk::beam::width); default none */
    /* CPU: the host's RTCDevice, whose own memory monitor then counts the BVH, or NULL for the
       library's device, which uses all threads. To limit them, pass one made with "threads=N". */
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

/* The pointers are in the memory of the map's device and valid until the map's next build,
   upload, copy, download into it, or clear. */
typedef struct CSKBeamMapData {
    const CSKBeamHeader* headers;
    const void* records;
    const CSKPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* as CSKPhotonMapData.generation */
    uint64_t handle;     /* GPU: the OptixTraversableHandle; otherwise 0 */
    /* GPU IAS or GAS: the primitives of the structure, each a csk::beam::GpuPiece (see
       BeamMapView::hit). Otherwise NULL. */
    const void* pieces;
    /* the footprint of the desc, or of a copied map until the next build or clear */
    CSKPixelFootprint pixel_footprint;
    /* GPU IAS: each piece is an instance, and its primitive is optixGetInstanceIndex()
       (csk::optix::beam_primitive). False past OptiX's instance limit, or if the low 8 bits
       of visibility_mask are 0. */
    bool instanced;
} CSKBeamMapData;

/* csk::beam::Query: a ray. origin and dir lie within +-1.844e18, dir is a unit vector, and
   t_near and t_far are >= 0. */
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

/* Called for every beam that meets the query's window with a time kernel > 0. Must not throw. */
typedef void (*CSKBeamVisitFunction)(void* user, uint32_t index, const CSKBeamHit* hit,
                                     float time_weight);

/* A point lookup in a beam map (the x, r and time of csk::Query). r > 0 clips each beam's
   width as it clips a photon's radius. A time < 0 means no time. */
typedef struct CSKPointQuery {
    float x[3];
    float time;
    float r;
} CSKPointQuery;

/* csk::beam::PointHit */
typedef struct CSKBeamPointHit {
    float dir[3];
    float s;
    float d2;
    float r;
    float k;
} CSKBeamPointHit;

/* Called for every beam whose kernel contains the point and whose time kernel is > 0. Must
   not throw. */
typedef void (*CSKBeamPointVisitFunction)(void* user, uint32_t index, const CSKBeamPointHit* hit,
                                          float time_weight);

/* Fails with CSK_ERROR_UNSUPPORTED in a build without beams (cskDeviceSupports "beams"). A
   NULL desc means the defaults of cskBeamMapDescInit. */
CSK_API CSKBeamMap cskNewBeamMap(CSKDevice device, const CSKBeamMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
CSK_API void cskReleaseBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
/* Builds the map from a store of the map's device and takes the store's beams, as
   cskPhotonMapBuild does, except that a GPU map keeps no memory. The times of a timed store
   are kept as given. The beams are cut, with the pixel footprint, into pieces 16 widths long
   (GPU: 8, or 16 as instances), so the structure grows with the beams' length over width. */
CSK_API bool cskBeamMapBuild(CSKBeamMap map, CSKBeamDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskBeamMapClear(CSKBeamMap map) CSK_NOEXCEPT;
CSK_API bool cskBeamMapGetData(CSKBeamMap map, CSKBeamMapData* data) CSK_NOEXCEPT;
/* CPU. Any thread may call it. */
CSK_API bool cskBeamMapGather(CSKBeamMap map, const CSKBeamQuery* query, CSKBeamVisitFunction visit,
                              void* user) CSK_NOEXCEPT;
/* CPU, any thread. The beams whose kernel contains the point: Point x Beam 2D [Jar11 6.2]. */
CSK_API bool cskBeamMapGatherPoint(CSKBeamMap map, const CSKPointQuery* query,
                                   CSKBeamPointVisitFunction visit, void* user) CSK_NOEXCEPT;
/* GPU. As Build, from the host's own arrays, which are in the map's device memory. */
CSK_API bool cskBeamMapBuildArrays(CSKBeamMap map, const CSKGpuBeamArrays* arrays) CSK_NOEXCEPT;
/* GPU. Copies a CPU beam map and builds the pieces and the structure. Does nothing if the map
   already has the CPU map's generation. */
CSK_API bool cskBeamMapUpload(CSKBeamMap map, CSKBeamMap cpu) CSK_NOEXCEPT;
/* GPU. Copies the map's beams into a CPU map, which cuts and builds them as a CPU build does,
   with the GPU map's pixel footprint and generation. */
CSK_API bool cskBeamMapDownload(CSKBeamMap map, CSKBeamMap cpu) CSK_NOEXCEPT;
/* GPU. As Upload, from another GPU map, which may be on another GPU device (by unified
   addressing). No work runs on the device of `from`. A failure leaves the map empty. */
CSK_API bool cskBeamMapCopyFrom(CSKBeamMap map, CSKBeamMap from) CSK_NOEXCEPT;

/* ------------------------------------------------------------ pairs, picks */

/* Point lookups in a GPU photon map, in its device memory: `count` positions of three floats,
   x_stride bytes apart, and, if not NULL, a radius per query (csk::Query::r: > 0 clips each
   deposit's radius) and a camera time per query (< 0: none). A stride of 0 means the item's
   size. Pointers and strides are multiples of 4, and x_stride is 0 or at least 12. */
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

/* Camera window lookups in a GPU beam map: `count` CSKBeamQuery in its device memory, `stride`
   bytes apart (0: sizeof(CSKBeamQuery)). The pointer and stride are multiples of 4. */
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

/* csk::RayQuery: the camera segment origin + t dir for t0 <= t < t1 (t1 = INFINITY: no end).
   dir has unit length. csk::RayQuery::r(t) clips the photons' radii. `time` is the camera
   time (< 0: none). */
typedef struct CSKRayQuery {
    float origin[3];
    float dir[3];
    float t0, t1;
    float r0, dr;
    float time;
} CSKRayQuery;

/* Camera segment lookups in a GPU photon map: `count` CSKRayQuery in its device memory,
   `stride` bytes apart (0: sizeof(CSKRayQuery)). The pointer and stride are multiples of 4. */
typedef struct CSKGpuRayQueries {
    uint32_t size;
    const CSKRayQuery* queries;
    uint32_t stride;
    uint32_t count;
} CSKGpuRayQueries;

static inline void cskGpuRayQueriesInit(CSKGpuRayQueries* q) {
    memset(q, 0, sizeof(*q));
    q->size = sizeof(*q);
}

typedef struct CSKGpuPairsImpl* CSKGpuPairs;

/* The pairs of a batch, in device memory and in no order. Each pair is the index of a query,
   then the index of a deposit or beam in the map's data. */
typedef struct CSKGpuPairsData {
    const uint32_t* pairs;
    uint32_t count;
} CSKGpuPairsData;

/* A GPU buffer for found pairs, with room for `capacity` pairs at first (8 bytes each). Finds
   grow it, and it also keeps their working memory. */
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice device, uint32_t capacity) CSK_NOEXCEPT;
CSK_API void cskRetainGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
/* The pairs of the last batch, valid until the next find. */
CSK_API bool cskGpuPairsGetData(CSKGpuPairs pairs, CSKGpuPairsData* data) CSK_NOEXCEPT;

/* GPU. Finds every (query, deposit) pair that csk::gather visits with the Uniform kernel, in
   batches of consecutive queries [first, last). use(user, first, last) reads each batch that
   has pairs, in device work that it queues on the stream. A batch whose pairs outgrow the
   buffer grows it and is searched again. A batch that the memory refuses is halved, and the
   pairs object keeps the smaller batch size. NONE walks the map's tree. An IAS or GAS uses the
   library's OptiX module, which for a PerQuery map builds a GAS over the query balls of each
   batch and traces the deposits. */
CSK_API bool cskPhotonMapFindPairs(CSKPhotonMap map, const CSKGpuQueries* queries,
                                   CSKGpuPairs pairs, CSKRangeFunction use,
                                   void* user) CSK_NOEXCEPT;
/* GPU. As cskPhotonMapFindPairs, for every (segment, deposit) pair that csk::gather_ray visits
   with the Uniform kernel: the pairs of the beam radiance estimate [Jar08] (P-B2D in UPBP).
   The host weighs each pair with csk::ray_visit. An IAS or GAS traces each segment against
   the deposits' boxes, and fails for a PerQuery map with CSK_ERROR_UNSUPPORTED. */
CSK_API bool cskPhotonMapFindRayPairs(CSKPhotonMap map, const CSKGpuRayQueries* queries,
                                      CSKGpuPairs pairs, CSKRangeFunction use,
                                      void* user) CSK_NOEXCEPT;
/* GPU. As cskPhotonMapFindPairs, for every (query, beam) pair that cskBeamMapGather visits. */
CSK_API bool cskBeamMapFindPairs(CSKBeamMap map, const CSKGpuBeamQueries* queries,
                                 CSKGpuPairs pairs, CSKRangeFunction use, void* user) CSK_NOEXCEPT;
/* GPU. As cskBeamMapFindPairs, for every (point, beam) pair that cskBeamMapGatherPoint visits.
   The points are given as the queries of cskPhotonMapFindPairs. */
CSK_API bool cskBeamMapFindPointPairs(CSKBeamMap map, const CSKGpuQueries* queries,
                                      CSKGpuPairs pairs, CSKRangeFunction use,
                                      void* user) CSK_NOEXCEPT;

/* The energy of a deposit for a pick: the sum over c < channels (1 to 4) of coeffs[c] times
   the float at `offset` + 4c bytes in the deposit's record. */
typedef struct CSKRecordEnergy {
    uint32_t offset;
    uint32_t channels;
    float coeffs[4];
} CSKRecordEnergy;

/* The arrays of a pick, in the memory of the map's device. Items are `stride` bytes apart (0:
   the item's size). Every pointer and stride is a multiple of 4. */
typedef struct CSKGpuPickDesc {
    uint32_t size;
    /* UNIFORM (the default): the CDF and credits of [CK20 6.1] with a box kernel. CONE picks
       in proportion to the cone kernel's estimate, which tested less efficient. */
    CSKKernel kernel;
    CSKRecordEnergy energy;
    const float* u; /* a uniform number in [0, 1) per query */
    uint32_t u_stride;
    uint32_t* index; /* out: the deposit picked, or 0xFFFFFFFF for none */
    uint32_t index_stride;
    float* scale; /* out: the scale of the pick (csk::Picked), or 0 for none */
    uint32_t scale_stride;
    /* Visibility [CK20 5], or NULL for no credits. With a guide, a query credits every deposit
       whose own radius contains it: `credit` times the deposit's weight at the query goes to
       the Surface cell named by the uint32_t at `guide_offset` bytes in the deposit's record. */
    const float* credit;
    uint32_t credit_stride;
    uint32_t guide_offset;
    /* NULL, or a count in device memory: the queries from index *count on pick nothing. */
    const uint32_t* count;
} CSKGpuPickDesc;

static inline void cskGpuPickDescInit(CSKGpuPickDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->kernel = CSK_KERNEL_UNIFORM;
}

typedef struct CSKGuideImpl* CSKGuide;

/* GPU. For each query, picks one deposit as csk::pick does, in proportion to the kernel at
   the clipped radius times the deposit's energy and time kernel [CK20 6.1], with the scale
   that turns its flux into the estimate, and makes the desc's credits. The work is queued
   without waiting, but a map's first OptiX pick makes its pipeline and waits. A non-empty
   PerQuery map with an IAS or GAS, and credits on a PerQuery map (its deposits have no radius
   of their own), fail with CSK_ERROR_UNSUPPORTED. Any thread may call it, and picks in one
   map may overlap. The map, the guide and the arrays must stay valid until the work is done. */
CSK_API bool cskPhotonMapPick(CSKPhotonMap map, const CSKGpuQueries* queries,
                              const CSKGpuPickDesc* desc, CSKGuide guide) CSK_NOEXCEPT;

/* -------------------------------------------------------------- cull masks */

/* Photon culling [Kern23 3.7] (cull.h): 2^22 hash cells of one bit, marked around the points
   where photons will be collected, so a pass stores only photons that a lookup can find. The
   estimate is unchanged for PerQuery, Global and Deposited radii, but not for Knn, whose radii
   depend on the stored photons. The mask is 512 KiB of its device's memory, within the budget. */
typedef struct CSKCullMaskImpl* CSKCullMask;

/* What csk::CullMaskView reads. Valid as long as the mask exists. */
typedef struct CSKCullMaskData {
    uint32_t* bits; /* 2^22 bits, set with relaxed atomic ORs */
    float inv_cell; /* 1 / the edge of a cell */
} CSKCullMaskData;

/* A mask with cells of edge 2 x radius and none marked, for lookups of radius up to `radius`
   (finite, > 0). On a GPU device the call waits for the stream. */
CSK_API CSKCullMask cskNewCullMask(CSKDevice device, float radius) CSK_NOEXCEPT;
CSK_API void cskRetainCullMask(CSKCullMask mask) CSK_NOEXCEPT;
CSK_API void cskReleaseCullMask(CSKCullMask mask) CSK_NOEXCEPT;
/* Unmarks every cell. Call it between passes. On a GPU device the work is queued. */
CSK_API bool cskCullMaskClear(CSKCullMask mask) CSK_NOEXCEPT;
CSK_API bool cskCullMaskGetData(CSKCullMask mask, CSKCullMaskData* data) CSK_NOEXCEPT;

/* ------------------------------------------------------------------ guides */

typedef enum CSKGuideKind { CSK_GUIDE_POWER = 0, CSK_GUIDE_PAIRS } CSKGuideKind;

typedef struct CSKEmitter {
    uint32_t light;    /* the host's id */
    uint32_t infinite; /* nonzero for an infinite light */
} CSKEmitter;

/* A caster of infinite radius is the whole sphere around each light. The host samples such a
   pair's photon as under Power: its own emission sampling takes the sample's u_dir, and it
   divides by the sample's density instead of Power's pmf. Each tile is a histogram over the
   light's own sampling domain [FG+ 4.1], so no photon leaves where the light does not emit.
   The photon's footprint [CK20 4.3] is 1 / sqrt(pi x density x the host's pdf): a cone_spread
   if the pdf is per solid angle, a cone_radius if per area (an infinite light's point). A
   Pairs desc with no casters (csk::GuideDesc::caster_free) has this as its only caster, with
   id 0xFFFFFFFF (csk::kNone). With the lights' powers as weights, its first pass is Power's. */
typedef struct CSKCaster {
    uint32_t id; /* the host's id, which the first hit of a Pairs photon must have. 0xFFFFFFFF
                    means any hit and, like an infinite radius, is only for a single caster. */
    float center[3];
    float radius; /* >= 0, or INFINITY for a single caster */
} CSKCaster;

typedef struct CSKGuideDesc {
    uint32_t size;
    CSKGuideKind kind;
    const CSKEmitter* emitters; /* NULL: emitter e is light e, not infinite */
    uint32_t n_emitters;
    const CSKCaster* casters; /* Pairs */
    /* Pairs. 0 with casters NULL means one caster with id 0xFFFFFFFF and infinite radius: the
       guide without casters. */
    uint32_t n_casters;
    /* Pairs: a prior weight per (emitter, caster), ordered by emitter, e.g. from
       csk::guide::ck20_prior. A pair whose share is 0 in float is left out of
       CSKGuideData.pairs. Power: a power per emitter. Weights are finite, >= 0, not all 0. */
    const float* weights;
    /* Pairs: the tile of a pair has tile_res^2 cells (0: 16). With n_photons, the side is
       also at most floor(sqrt(N / 4p)), and at least 1, where p counts the pairs of nonzero
       weight: the N / 4 cells of [CK20 4.3] shared among the pairs. 0xFFFFFFFF with n_photons
       gives that size without a bound. The default 16 has no source: it tested better than
       the unbounded size on most scenes, but several times worse where a distant light's tile
       spans the scene (a sunlit sea). */
    uint32_t tile_res;
    uint64_t n_photons; /* Pairs: the photons emitted per pass (N in CK20); 0: not given */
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

/* What csk::guide::GuideView and FeedbackView read. The pointers are in the memory of the
   guide's device and valid until the guide's next build, update, reset or upload. */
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
    /* n_feedback cells each. Credits are relaxed atomic adds that stop at 2^64 - 1
       (csk::guide::credit, cskGuideCollect), so a sum does not depend on their order. */
    uint64_t* feedback_surface;
    uint64_t* feedback_beam;
    uint32_t n_feedback;
    /* 0 at first. Every build, update and reset takes a larger value that no other guide or
       map has had, until the shared counter wraps at 2^32. On a GPU device, an emission upload
       takes the generation of `from`, and a guide without an emission (after a failed build,
       update, reset or emission upload) has 0. */
    uint32_t generation;
} CSKGuideData;

typedef enum CSKChannel { CSK_CHANNEL_SURFACE = 0, CSK_CHANNEL_BEAM } CSKChannel;

CSK_API CSKGuide cskNewGuide(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskRetainGuide(CSKGuide guide) CSK_NOEXCEPT;
CSK_API void cskReleaseGuide(CSKGuide guide) CSK_NOEXCEPT;

/* Every call first empties the guide, so a refused or failed build leaves it empty. Pairs
   whose cells would exceed the memory budget are refused, and the host then falls back to
   Power. The arrays of the desc are host memory. On a GPU device the call waits for the
   stream, and the table of priors is the CPU's bit for bit. */
CSK_API bool cskGuideBuild(CSKGuide guide, const CSKGuideDesc* desc) CSK_NOEXCEPT;
/* Call before photon pass k >= 1. Folds every credit so far into the table [CK20 eqs. 6-7]
   and blends in the prior with t = 1 / (k + 1). Power learns nothing: the call changes
   nothing, not even the generation. On a GPU device the call folds the feedback tables after
   the work queued on the stream, zeroes them and waits. The table is then the CPU's except
   in the last bits, from the order of one sum. A GPU guide without an emission, or a Pairs
   guide without its visibility and feedback tables of its cells, refuses the call with
   CSK_ERROR_INVALID_OPERATION and changes nothing. A failed update leaves no emission. */
CSK_API bool cskGuideUpdate(CSKGuide guide, uint32_t pass) CSK_NOEXCEPT;
/* Forgets what was learned. On a GPU device it waits, and is refused or fails as Update is. */
CSK_API bool cskGuideReset(CSKGuide guide) CSK_NOEXCEPT;
CSK_API bool cskGuideGetData(CSKGuide guide, CSKGuideData* data) CSK_NOEXCEPT;

/* GPU guides. `from` and `into` must be guides of CPU devices, or the call fails with
   CSK_ERROR_INVALID_ARGUMENT. The parts that Upload copies: */
#define CSK_GPU_GUIDE_EMISSION 1u /* what csk::guide::sample and aim read */
#define CSK_GPU_GUIDE_FEEDBACK 2u /* the cells csk::guide::credit adds to, a table per channel */
/* The visibility of a Pairs guide [CK20 eq. 6], which Update needs. It goes with the emission
   and takes 16 bytes per cell plus the fold's scratch memory. */
#define CSK_GPU_GUIDE_VISIBILITY 4u

/* Copies `parts` of a CPU guide to a GPU guide and waits for the stream. The emission is
   copied if the generation of `from` is not the one copied last. The feedback tables are
   allocated and zeroed if their cell count is not that of `from`, with a host copy for
   Collect that is charged to the device's parent, if any. They keep their credits across a
   build or reset of `from` with the same cell count: Discard drops those. The visibility is
   copied with the emission, or alone if the GPU guide has the emission of `from` without
   one. An emission copied without the visibility drops the GPU guide's. With nothing to
   copy, there is no CUDA call. A failed upload leaves the parts it was copying empty. */
CSK_API bool cskGuideUpload(CSKGuide guide, CSKGuide from, uint32_t parts) CSK_NOEXCEPT;
/* Adds a GPU guide's feedback tables for `channels`, a set of 1u << CSKChannel, to a CPU
   guide with the same cell count, then zeroes them. It runs after the work queued on the
   stream and waits. Ordering credits from other work around the call is the host's task.
   Any thread may call it, also during rendering. With no tables or channels there is no CUDA
   call. A different cell count fails with CSK_ERROR_INVALID_ARGUMENT, and a failed host copy
   (made by a built guide's first collect) with CSK_ERROR_OUT_OF_MEMORY: both change nothing.
   After CSK_ERROR_DEVICE the credits may be lost. */
CSK_API bool cskGuideCollect(CSKGuide guide, CSKGuide into, uint32_t channels) CSK_NOEXCEPT;
/* Zeroes a GPU guide's feedback tables without adding them, e.g. for a restart. Does not wait. */
CSK_API bool cskGuideDiscard(CSKGuide guide) CSK_NOEXCEPT;

CSK_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif
