/* OpenCaustics GPU runtime: the C ABI (C99), on CUDA. CUDA's and OptiX's types cross it as
   integers and pointers, so it includes neither's headers. A build without
   OPENCAUSTICS_ENABLE_GPU has every entry point, and each fails with OC_ERROR_UNSUPPORTED
   (ocDeviceSupports "gpu").

   The calls that do CUDA work (ocNewGpuDevice, ocDeviceSetMemoryBudget with
   OC_MEMORY_BUDGET_AUTO, and those on a GPU device's objects) make the device's CUDA context
   current and restore the calling thread's on return, and queue their work on the device's
   stream. One that finds a CUDA error pending that is not the library's does nothing and
   fails with OC_ERROR_DEVICE, leaving the error to its owner; releases free what they hold
   all the same, and leave such an error pending. Memory the budget, the host's allocator or
   CUDA refuses gives OC_ERROR_OUT_OF_MEMORY, and any other failed CUDA or OptiX call of the
   library's OC_ERROR_DEVICE, naming the call and its result; the library consumes its CUDA
   error (cudaGetLastError), which a sticky fault returns again at every later call.
   Uploads, builds, collects, compacts and downloads that make a CUDA call wait for the
   stream (cudaStreamSynchronize) before they return; discards, clears and the Get calls do
   not.
   Calls on one object must not overlap; separate objects may be used from separate
   threads. */
#pragma once

#include <opencaustics/opencaustics.h>

#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
extern "C" {
#endif
OC_API_NAMESPACE_BEGIN

/* The host's device memory, shaped as cuda::mr's stream-ordered resource (CCCL
   cuda/__memory_resource/resource.h): `bytes` aligned to `alignment` (a power of two, at most
   128, OptiX's for acceleration structures) on the device's context, which is current; NULL
   refuses (OC_ERROR_OUT_OF_MEMORY). free gets each pointer alloc returned, with its bytes and
   alignment, once the work that uses it is queued on `stream`. */
typedef void* (*OCGpuAllocFunction)(void* user, void* stream, size_t bytes, size_t alignment);
typedef void (*OCGpuFreeFunction)(void* user, void* stream, void* ptr, size_t bytes,
                                  size_t alignment);

typedef struct OCGpuDeviceDesc {
    uint32_t size;         /* sizeof(OCGpuDeviceDesc), so fields can be appended */
    uint32_t view_version; /* OC_VIEW_VERSION */
    int32_t cuda_device;   /* cudaSetDevice's ordinal (0), in CUDA_DEVICE_ORDER: fastest first
                              by default, not nvidia-smi's order */
    /* A CUcontext on cuda_device that the host made, or NULL for the device's primary
       context, the CUDA runtime's. */
    void* cuda_context;
    void* stream; /* a cudaStream_t of that context; NULL: its legacy default stream */
    /* An OptixDeviceContext on that context, or NULL for none. With one,
       optix_function_table is the host's table (&OPTIX_FUNCTION_TABLE_SYMBOL, before OptiX 9
       &g_optixFunctionTable), and optix_abi_version its OPTIX_ABI_VERSION, which must be the
       one the runtime was compiled with (else OC_ERROR_VERSION_MISMATCH); oc::gpu::DeviceDesc
       fills both from OptiX 9's headers. The runtime calls OptiX through that table only, and
       compiles against OptiX 7.1's headers or later (each release to 9.1 checked). */
    void* optix_context;
    const void* optix_function_table;
    uint32_t optix_abi_version;
    /* OC_MEMORY_BUDGET_AUTO (the default, opencaustics.h), 0 for unlimited, or bytes */
    int64_t memory_budget;
    OCErrorFunction error; /* NULL: the parent's, if any */
    void* error_user;
    OCGpuAllocFunction alloc; /* both or neither; NULL: cudaMalloc and cudaFree */
    OCGpuFreeFunction free;
    void* alloc_user;
} OCGpuDeviceDesc;

static inline void ocGpuDeviceDescInit(OCGpuDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = OC_VIEW_VERSION;
    d->memory_budget = OC_MEMORY_BUDGET_AUTO;
}

/* A device for GPU objects on one CUDA device. It is an OCDevice: ocRetainDevice,
   ocReleaseDevice, ocGetDeviceError, ocDeviceSupports, ocDeviceSetMemoryBudget and
   ocDeviceGetStat take it, and the CPU's entry points refuse it (OC_ERROR_INVALID_ARGUMENT).
   The parent, a CPU device or null, is kept alive by it. The desc's cuda_context, stream,
   optix_context, optix_function_table and alloc_user stay the host's, and must outlive the
   device and every object made on it. Null on failure, with the error passed to the callback
   (the desc's, else the parent's) and kept for ocGetDeviceError(NULL). */
OC_API OCDevice ocNewGpuDevice(OCDevice parent, const OCGpuDeviceDesc* desc) OC_NOEXCEPT;

/* ---------------------------------------------------------------- GPU maps */

/* A GPU map's acceleration structure over its deposits' boxes, built by OptiX (a device
   without an OptiX context makes NONE maps only). IAS: one instance of the map's GAS, the
   identity, whose sbt_offset and visibility_mask are the desc's; OptiX adds the instance's
   SBT offset to the ray's, so with the default 0 the ray's names the hit group. GAS: the bare
   GAS, for a host to put under its own instances. NONE: the arrays only, for the core's kd
   walk (PhotonMapView). */
typedef enum OCGpuAccel { OC_GPU_ACCEL_IAS = 0, OC_GPU_ACCEL_GAS, OC_GPU_ACCEL_NONE } OCGpuAccel;

/* OCGpuMapDesc.geometry_flags' default: the map type's OptixGeometryFlags, a photon map's
   REQUIRE_SINGLE_ANYHIT_CALL (oc::optix's pick and gather), a beam map's DISABLE_ANYHIT
   (mr-sanders', whose intersection programs gather). */
#define OC_GPU_GEOMETRY_FLAGS_DEFAULT 0xFFFFFFFFu

typedef struct OCGpuMapDesc {
    uint32_t size;
    OCGpuAccel accel;
    uint32_t sbt_offset;      /* IAS: the instance's, at most OptiX's limit on the device */
    uint32_t visibility_mask; /* IAS: the instance's */
    uint32_t geometry_flags;  /* the GAS's one input's OptixGeometryFlags */
    bool compact;             /* compacted after the build, where that is smaller */
} OCGpuMapDesc;

static inline void ocGpuMapDescInit(OCGpuMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->accel = OC_GPU_ACCEL_IAS;
    d->visibility_mask = 0xFF;
    d->geometry_flags = OC_GPU_GEOMETRY_FLAGS_DEFAULT;
    d->compact = true;
}

typedef struct OCGpuPhotonMapImpl* OCGpuPhotonMap;

typedef struct OCGpuPhotonMapData {
    /* Device memory, as OCPhotonMapData's. NONE: count nodes and records. IAS or GAS: count
       photons (oc::optix::Photon<R>), each a record of record_bytes, then at the next multiple
       of 4 B its OCPhotonHeader, so ((record_bytes + 3) & ~3) + 24 B a photon, as records
       aligned to at most 8 B fit them. */
    const OCPhotonHeader* nodes;
    const void* records;
    const void* photons;
    const OCPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* the CPU map's last uploaded, a device build's own, or 0 */
    uint64_t handle;     /* the OptixTraversableHandle; 0 with NONE or when empty */
    uint32_t kd;         /* 1: kd order (uploaded; under NONE a PhotonMapView's); 0: device-built */
    float lo[3], hi[3];  /* an uploaded map's box (ocPhotonMapGetBounds); else lo > hi */
} OCGpuPhotonMapData;

/* An empty photon map on a GPU device. */
OC_API OCGpuPhotonMap ocNewGpuPhotonMap(OCDevice gpu, const OCGpuMapDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainGpuPhotonMap(OCGpuPhotonMap map) OC_NOEXCEPT;
OC_API void ocReleaseGpuPhotonMap(OCGpuPhotonMap map) OC_NOEXCEPT;

/* Copies a CPU map (any CPU device's) to the device, in its kd order, and builds the
   acceleration structure over its deposits' balls, pos +- radius clamped to +-FLT_MAX where
   it overflows, as an infinite radius's does; it waits for the work. Under an IAS or GAS, each
   deposit's record and node are interleaved (OCGpuPhotonMapData) by strided copies on the
   device into memory the map keeps across uploads and builds, grown as they need it, until a
   clear, a failure or an empty map frees it. At the GPU map's generation it returns true at
   once, with no CUDA call.
   Otherwise, unless a CUDA error not the library's is pending (when it does nothing), it first
   empties the GPU map, so a refused or failed upload leaves it empty and without a
   generation, and the next one copies again. An empty CPU map, whatever its last build,
   leaves it empty at the CPU map's generation. A PerQuery build's deposits are refused with an
   acceleration structure (OC_ERROR_UNSUPPORTED), and more deposits than OptiX's GAS holds
   (OC_ERROR_CAPACITY). The CPU map must not be built or cleared meanwhile. */
OC_API bool ocGpuPhotonMapUpload(OCGpuPhotonMap map, OCPhotonMap cpu) OC_NOEXCEPT;
/* Frees what the map holds and forgets its generation. It queues no work and does not wait
   itself; the free it calls may (cudaFree, the default, "may perform implicit
   synchronization"). */
OC_API void ocGpuPhotonMapClear(OCGpuPhotonMap map) OC_NOEXCEPT;
/* No CUDA call; valid until the next upload, build or clear. */
OC_API bool ocGpuPhotonMapGetData(OCGpuPhotonMap map, OCGpuPhotonMapData* data) OC_NOEXCEPT;

typedef struct OCGpuBeamMapImpl* OCGpuBeamMap;

typedef struct OCGpuBeamMapData {
    const OCBeamHeader* headers; /* device memory, as OCBeamMapData's */
    const void* records;
    const OCPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* the CPU map's last uploaded, or 0 */
    uint64_t handle;     /* the OptixTraversableHandle; 0 with NONE or when empty */
} OCGpuBeamMapData;

/* An empty beam map on a GPU device; unsupported without beams (ocDeviceSupports "beams"). */
OC_API OCGpuBeamMap ocNewGpuBeamMap(OCDevice gpu, const OCGpuMapDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainGpuBeamMap(OCGpuBeamMap map) OC_NOEXCEPT;
OC_API void ocReleaseGpuBeamMap(OCGpuBeamMap map) OC_NOEXCEPT;
/* Copies a CPU beam map (any CPU device's) to the device and builds the acceleration
   structure over its beams' boxes (oc::beam::bounds); it waits for the work. Generations,
   failures, an empty map and OptiX's GAS limit as ocGpuPhotonMapUpload's. The CPU map must not
   be built or cleared meanwhile. */
OC_API bool ocGpuBeamMapUpload(OCGpuBeamMap map, OCBeamMap cpu) OC_NOEXCEPT;
/* As ocGpuPhotonMapClear. */
OC_API void ocGpuBeamMapClear(OCGpuBeamMap map) OC_NOEXCEPT;
/* No CUDA call; valid until the next upload or clear. */
OC_API bool ocGpuBeamMapGetData(OCGpuBeamMap map, OCGpuBeamMapData* data) OC_NOEXCEPT;

/* ------------------------------------------------------------------ guides */

/* ocGpuGuideUpload's parts */
#define OC_GPU_GUIDE_EMISSION 1u /* what oc::guide::sample and aim read */
#define OC_GPU_GUIDE_FEEDBACK 2u /* the cells oc::guide::credit adds to, a table a channel */

typedef struct OCGpuGuideImpl* OCGpuGuide;

/* A CPU guide's copy on a GPU device. The CPU guides it takes may be any CPU device's. */
OC_API OCGpuGuide ocNewGpuGuide(OCDevice gpu) OC_NOEXCEPT;
OC_API void ocRetainGpuGuide(OCGpuGuide guide) OC_NOEXCEPT;
OC_API void ocReleaseGpuGuide(OCGpuGuide guide) OC_NOEXCEPT;
/* Copies `parts` of cpu, and syncs the stream. The emission is copied when cpu's generation is
   not the one it copied last; the feedback tables are allocated and zeroed when cpu's
   n_feedback is not theirs, with a host copy of both for ocGpuGuideCollect, which the
   device's parent, if any, accounts for; after a build, reset or load of cpu that keeps the
   count, ocGpuGuideDiscard drops the credits made before it. An upload with nothing to copy
   makes no CUDA call. A failed one leaves the parts it was copying empty, so a retry copies
   them. */
OC_API bool ocGpuGuideUpload(OCGpuGuide guide, OCGuide cpu, uint32_t parts) OC_NOEXCEPT;
/* The copy as OCGuideData, every pointer a device pointer; its generation is the emission's
   (0: none). No CUDA call. */
OC_API bool ocGpuGuideGetData(OCGpuGuide guide, OCGuideData* data) OC_NOEXCEPT;
/* Adds the feedback tables of `channels`, a set of 1u << OCChannel, to cpu (ocGuideAddFeedback)
   and zeroes them, after the work queued on the stream before it, and syncs; credits from
   other work (other streams', or the stream's queued during the call) are the host's to order
   before or after it, else they may be zeroed uncollected. cpu has the tables' cell count (else
   OC_ERROR_INVALID_ARGUMENT, with nothing changed). Any thread, during rendering too. With no
   tables or no channels, no CUDA call. On OC_ERROR_DEVICE the credits collected may be lost. */
OC_API bool ocGpuGuideCollect(OCGpuGuide guide, OCGuide cpu, uint32_t channels) OC_NOEXCEPT;
/* Zeroes the feedback tables on the stream, adding nothing (a restart's); no sync. With no
   tables, no CUDA call. */
OC_API bool ocGpuGuideDiscard(OCGpuGuide guide) OC_NOEXCEPT;

/* ---------------------------------------------------------------- deposits */

typedef struct OCGpuDepositsDesc {
    uint32_t size;
    uint32_t slots;        /* a wave's photons, slot i photon i's: at most INT_MAX (CUB's) */
    uint32_t record_bytes; /* the host's payload per deposit, as OCPassDesc's */
    bool timed;            /* every deposit has an OCPhotonTime */
    uint64_t capacity;     /* the store's deposits, at most 2^32 - 1; 0: slots */
} OCGpuDepositsDesc;

static inline void ocGpuDepositsDescInit(OCGpuDepositsDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

/* Where the host's device code leaves a wave's deposits (oc::gpu::DepositSlots): slot i's
   node, record and time, and stored[i] = 1 once it holds one. Device pointers. */
typedef struct OCGpuDepositSlots {
    OCPhotonHeader* nodes;
    void* records;       /* NULL without records */
    OCPhotonTime* times; /* a timed store's, else NULL */
    uint8_t* stored;
    uint32_t n;
} OCGpuDepositSlots;

/* The store: count deposits in compaction order. Device pointers. */
typedef struct OCGpuDepositArrays {
    uint32_t size;
    const OCPhotonHeader* nodes;
    const void* records;       /* NULL without records */
    const OCPhotonTime* times; /* a timed store's, else NULL */
    uint32_t count;
    uint32_t record_bytes;
} OCGpuDepositArrays;

typedef struct OCGpuDepositsImpl* OCGpuDeposits;

/* A wave's deposit slots, their flags zeroed, and the store Compact appends them to; the
   device accounts for both and for CUB's scratch: per slot 29 B (node, flag and the select's
   4 B index), the record and 8 B if timed; per deposit of the capacity 24 B, the record and
   8 B if timed; and 4 B. Syncs. */
OC_API OCGpuDeposits ocNewGpuDeposits(OCDevice gpu, const OCGpuDepositsDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainGpuDeposits(OCGpuDeposits deposits) OC_NOEXCEPT;
OC_API void ocReleaseGpuDeposits(OCGpuDeposits deposits) OC_NOEXCEPT;
/* The slots, which stay until the object's release. No CUDA call. */
OC_API bool ocGpuDepositsGetSlots(OCGpuDeposits deposits, OCGpuDepositSlots* slots) OC_NOEXCEPT;
/* Appends to the store, in slot order, the slots of [0, count) that are stored and whose
   position (timed: and t and h) is finite, as ocPassAppend keeps them, then zeroes their
   flags; after the work queued on the stream before it, and syncs. A wave abandoned before
   its Compact leaves its flags set: ocGpuDepositsClear before the next wave. Past the
   capacity the store fails as a whole (OC_ERROR_CAPACITY), that wave's flags zeroed, and
   Compact, Download and GetArrays fail likewise until Clear. count 0 makes no CUDA call. */
OC_API bool ocGpuDepositsCompact(OCGpuDeposits deposits, uint32_t count) OC_NOEXCEPT;
/* Appends the store to block `block` of a photon pass of any CPU device with the store's
   record_bytes and timing (ocPassAppend), through a host copy that the GPU device's parent,
   if any, accounts for and keeps; syncs. Then empties the store. Where the copy fails (the
   parent's budget, or CUDA), the store stays as it was, so a retry appends it. Where the
   pass refuses the append (its capacity or budget) or has failed already (false at once,
   without an error, as ocPassAppend), the store is dropped: a failed pass refuses every
   later append until it is taken. An empty store makes no CUDA call. */
OC_API bool ocGpuDepositsDownload(OCGpuDeposits deposits, OCPass pass, uint32_t block) OC_NOEXCEPT;
/* The store, valid until the next Compact, Download, Clear or build that takes it. No CUDA
   call. */
OC_API bool ocGpuDepositsGetArrays(OCGpuDeposits deposits, OCGpuDepositArrays* arrays) OC_NOEXCEPT;
/* Empties the store, ends its failure and zeroes every slot's flag, on the stream; no sync. */
OC_API bool ocGpuDepositsClear(OCGpuDeposits deposits) OC_NOEXCEPT;

/* Builds the map on the device over arrays.count deposits that device code left in device
   memory of the map's device, as a store holds them (ocGpuDepositsGetArrays, or the host's own
   append), queued on the device's stream before it or finished; it copies them, so the arrays
   stay the caller's, and waits for the work. The radius is the policy's: Global's
   (oc::radius::global) for every deposit, or Deposited's, the deposit's own, where NaN or
   negative fails the build (OC_ERROR_INVALID_ARGUMENT) and +inf finds within each query's
   radius, its box clamped as ocGpuPhotonMapUpload's; a position that is not finite fails it
   too. The map keeps the arrays' order, not a kd order (OCGpuPhotonMapData.kd 0), so it is
   for oc::optix's programs, not the kd walk, and has a new generation of its own. Unless a
   CUDA error not the library's is pending (when it does nothing), it first empties the map, so
   the arrays must not be the map's own (ocGpuPhotonMapGetData's), and a refused or failed build
   leaves it empty and without a generation. Knn and PerQuery radii and timed deposits are
   refused (OC_ERROR_UNSUPPORTED: they need the CPU map), as are more deposits than OptiX's GAS
   holds with an acceleration structure (OC_ERROR_CAPACITY). */
OC_API bool ocGpuPhotonMapBuild(OCGpuPhotonMap map, const OCGpuDepositArrays* arrays,
                                const OCRadiusDesc* radius) OC_NOEXCEPT;
/* The same over the store of deposits on the map's device, taking its arrays as
   ocPhotonMapBuild takes its pass: the store is left empty, and the next ocGpuDepositsCompact
   allocates its arrays again. Under NONE the map holds them, so to hold one store's memory,
   not two, clear the map before that; under an IAS or GAS it frees them once its photons hold
   their copy. Refused arguments leave the store as it was: those above, deposits of another
   device, and a store that has failed (OC_ERROR_CAPACITY), and so does a refused allocation
   of the photons; a refused deposit or any other allocation fails the build after the store
   is taken. */
OC_API bool ocGpuPhotonMapBuildDeposits(OCGpuPhotonMap map, OCGpuDeposits deposits,
                                        const OCRadiusDesc* radius) OC_NOEXCEPT;

OC_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif
