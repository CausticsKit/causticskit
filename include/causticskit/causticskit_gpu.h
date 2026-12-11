/* CausticsKit GPU runtime: the C ABI (C99), on CUDA. CUDA's and OptiX's types cross it as
   integers and pointers, so it includes neither's headers. A build without
   CAUSTICSKIT_ENABLE_GPU has every entry point, and each fails with CSK_ERROR_UNSUPPORTED
   (cskDeviceSupports "gpu").

   The calls that do CUDA work (cskNewGpuDevice, cskPhotonMapBuildWith, cskDeviceSetMemoryBudget
   with CSK_MEMORY_BUDGET_AUTO, and those on a GPU device's objects) make the device's CUDA
   context current and restore the calling thread's on return, and queue their work on the device's
   stream. One that finds a CUDA error pending that is not the library's does nothing and
   fails with CSK_ERROR_DEVICE, leaving the error to its owner; releases free what they hold
   all the same, and leave such an error pending. Memory the budget, the host's allocator or
   CUDA refuses gives CSK_ERROR_OUT_OF_MEMORY, and any other failed CUDA or OptiX call of the
   library's CSK_ERROR_DEVICE, naming the call and its result; the library consumes its CUDA
   error (cudaGetLastError), which a sticky fault returns again at every later call.
   Uploads, copies, builds, collects, compacts, downloads and each search of a find that make a CUDA
   call wait for the stream (cudaStreamSynchronize) before they return; discards, clears and the
   Get calls do not. cskPhotonMapBuildWith's GPU device only helps: what fails on it is a
   warning. Calls on one object must not overlap; separate objects may be used from separate
   threads. */
#pragma once

#include <causticskit/causticskit.h>

#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
extern "C" {
#endif
CSK_API_NAMESPACE_BEGIN

/* The host's device memory, shaped as cuda::mr's stream-ordered resource (CCCL
   cuda/__memory_resource/resource.h): `bytes` aligned to `alignment` (a power of two, at most
   128, OptiX's for acceleration structures) on the device's context, which is current; NULL
   refuses (CSK_ERROR_OUT_OF_MEMORY). free gets each pointer alloc returned, with its bytes and
   alignment, once the work that uses it is queued on `stream`, and must not let the memory be
   reused before that work has run, as cudaFreeAsync on `stream` does (cudaFree does not wait
   for a pointer from cudaMallocAsync). */
typedef void* (*CSKGpuAllocFunction)(void* user, void* stream, size_t bytes, size_t alignment);
typedef void (*CSKGpuFreeFunction)(void* user, void* stream, void* ptr, size_t bytes,
                                   size_t alignment);

typedef struct CSKGpuDeviceDesc {
    uint32_t size;         /* sizeof(CSKGpuDeviceDesc), so fields can be appended */
    uint32_t view_version; /* CSK_VIEW_VERSION */
    int32_t cuda_device;   /* cudaSetDevice's ordinal (0), in CUDA_DEVICE_ORDER: fastest first
                              by default, not nvidia-smi's order */
    /* A CUcontext on cuda_device that the host made, or NULL for the device's primary
       context, the CUDA runtime's. */
    void* cuda_context;
    void* stream; /* a cudaStream_t of that context; NULL: its legacy default stream */
    /* An OptixDeviceContext on that context, or NULL for none. With one,
       optix_function_table is the host's table (&OPTIX_FUNCTION_TABLE_SYMBOL, before OptiX 9
       &g_optixFunctionTable), and optix_abi_version its OPTIX_ABI_VERSION, which must be the
       one the runtime was compiled with (else CSK_ERROR_VERSION_MISMATCH); csk::gpu::DeviceDesc
       fills both from OptiX 9's headers. The runtime calls OptiX through that table only, and
       compiles against OptiX 7.1's headers or later (each release to 9.1 checked). */
    void* optix_context;
    const void* optix_function_table;
    uint32_t optix_abi_version;
    /* CSK_MEMORY_BUDGET_AUTO (the default, causticskit.h), 0 for unlimited, or bytes */
    int64_t memory_budget;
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

/* A device for GPU objects on one CUDA device. It is a CSKDevice: cskRetainDevice,
   cskReleaseDevice, cskGetDeviceError, cskDeviceSupports, cskDeviceSetMemoryBudget and
   cskDeviceGetStat take it, and the CPU's entry points refuse it (CSK_ERROR_INVALID_ARGUMENT)
   but cskPhotonMapBuildWith. The parent, a CPU device or null, is kept alive by it. The desc's
   cuda_context, stream, optix_context, optix_function_table and alloc_user stay the host's, and
   must outlive the device and every object made on it. Null on failure, with the error passed
   to the callback (the desc's, else the parent's) and kept for cskGetDeviceError(NULL). */
CSK_API CSKDevice cskNewGpuDevice(CSKDevice parent, const CSKGpuDeviceDesc* desc) CSK_NOEXCEPT;

/* ---------------------------------------------------------------- GPU maps */

/* A GPU map's acceleration structure over its deposits' boxes, built by OptiX (a device
   without an OptiX context makes NONE maps only). IAS: one instance of the map's GAS, the
   identity, whose sbt_offset and visibility_mask are the desc's; OptiX adds the instance's
   SBT offset to the ray's, so with the default 0 the ray's names the hit group. GAS: the bare
   GAS, for a host to put under its own instances. NONE: the arrays only, for the core's kd
   walk (PhotonMapView). */
typedef enum CSKGpuAccel {
    CSK_GPU_ACCEL_IAS = 0,
    CSK_GPU_ACCEL_GAS,
    CSK_GPU_ACCEL_NONE
} CSKGpuAccel;

/* CSKGpuMapDesc.geometry_flags' default: REQUIRE_SINGLE_ANYHIT_CALL, as the library's own
   lookups need (csk::optix's pick and gather, the finds of pairs). A host whose intersection
   programs gather and report nothing may set DISABLE_ANYHIT. */
#define CSK_GPU_GEOMETRY_FLAGS_DEFAULT 0xFFFFFFFFu

/* CSKGpuMapDesc.build_quality, Embree's RTCBuildQuality values: the structures' OptiX
   PREFER_FAST_BUILD, no preference or PREFER_FAST_TRACE. */
typedef enum CSKBuildQuality {
    CSK_BUILD_QUALITY_LOW = 0,
    CSK_BUILD_QUALITY_MEDIUM,
    CSK_BUILD_QUALITY_HIGH
} CSKBuildQuality;

typedef struct CSKGpuMapDesc {
    uint32_t size;
    CSKGpuAccel accel;
    uint32_t sbt_offset;      /* IAS: the instance's, at most OptiX's limit on the device */
    uint32_t visibility_mask; /* IAS: the instance's */
    uint32_t geometry_flags;  /* the GAS's one input's OptixGeometryFlags */
    bool compact;             /* compacted after the build, where that is smaller */
    uint32_t np; /* a beam map's built time widths: CSKBeamMapDesc's np (16); a photon map's
                    radius desc has its own */
    CSKBuildQuality build_quality; /* HIGH */
    /* a beam map's device builds' beams' (csk::beam::width), as CSKBeamMapDesc's; an upload
       takes the CPU map's. None */
    CSKPixelFootprint pixel_footprint;
} CSKGpuMapDesc;

static inline void cskGpuMapDescInit(CSKGpuMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->accel = CSK_GPU_ACCEL_IAS;
    d->visibility_mask = 0xFF;
    d->geometry_flags = CSK_GPU_GEOMETRY_FLAGS_DEFAULT;
    d->compact = true;
    d->np = 16;
    d->build_quality = CSK_BUILD_QUALITY_HIGH;
}

typedef struct CSKGpuPhotonMapImpl* CSKGpuPhotonMap;

typedef struct CSKGpuPhotonMapData {
    /* Device memory, as CSKPhotonMapData's. NONE: count nodes and records. IAS or GAS: count
       photons (csk::optix::Photon<R>), each a record of record_bytes, then at the next multiple
       of 4 B its CSKPhotonHeader, so ((record_bytes + 3) & ~3) + 24 B a photon, as records
       aligned to at most 8 B fit them. */
    const CSKPhotonHeader* nodes;
    const void* records;
    const void* photons;
    const CSKPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* the copied map's (CPU or GPU), a device build's own, or 0 */
    uint64_t handle;     /* the OptixTraversableHandle; 0 with NONE or when empty */
    /* the copied map's box or a kd order's (cskPhotonMapGetBounds); else lo > hi */
    float lo[3], hi[3];
} CSKGpuPhotonMapData;

/* An empty photon map on a GPU device. */
CSK_API CSKGpuPhotonMap cskNewGpuPhotonMap(CSKDevice gpu, const CSKGpuMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainGpuPhotonMap(CSKGpuPhotonMap map) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuPhotonMap(CSKGpuPhotonMap map) CSK_NOEXCEPT;

/* Copies a CPU map (any CPU device's) to the device, in its kd order, and builds the
   acceleration structure over its deposits' balls, pos +- radius clamped to +-FLT_MAX where
   it overflows, as an infinite radius's does; it waits for the work. Under an IAS or GAS, each
   deposit's record and node are interleaved (CSKGpuPhotonMapData) by strided copies on the
   device into memory the map keeps across uploads and builds, grown as they need it, until a
   clear, a failure or an empty map frees it. At the GPU map's generation it returns true at
   once, with no CUDA call.
   Otherwise, unless a CUDA error not the library's is pending (when it does nothing), it first
   empties the GPU map, so a refused or failed upload leaves it empty and without a
   generation, and the next one copies again. An empty CPU map, whatever its last build,
   leaves it empty at the CPU map's generation. A PerQuery build's deposits are refused with an
   acceleration structure (CSK_ERROR_UNSUPPORTED), and more deposits than OptiX's GAS holds
   (CSK_ERROR_CAPACITY). The CPU map must not be built or cleared meanwhile. */
CSK_API bool cskGpuPhotonMapUpload(CSKGpuPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* Copies the GPU map into a CPU map (any CPU device's) as a CPU build over its deposits would
   hold them, but, where the device ordered them or found their Knn radii, for
   cskGpuPhotonMapBuild's differences from cskPhotonMapBuild: in a kd order with their radii and
   reach, their records, times and box, the build's radius policy, and
   the GPU map's generation, so that an upload of it to this map copies nothing. Under an IAS
   or GAS the deposits are first copied apart from their records on the device, 24 B a
   deposit and its record, and, where they are in no kd order (a device build's Global or
   Deposited radii), put in kd order there, as many bytes again and the order's scratch (about
   31 B a deposit, and CUB's own); it waits. When the CPU map holds the GPU map's generation
   it returns true at once, with no CUDA call. Otherwise a failure leaves the CPU map empty, as
   a failed cskPhotonMapBuild; a CUDA error not the library's pending does nothing. The GPU map
   must not be built, uploaded, copied into or cleared meanwhile. */
CSK_API bool cskGpuPhotonMapDownload(CSKGpuPhotonMap map, CSKPhotonMap cpu) CSK_NOEXCEPT;
/* Copies another GPU map, of any GPU device, into this one, as cskGpuPhotonMapUpload copies a
   CPU map: the other map's deposits (under an IAS or GAS first copied apart from their records
   on its device and, into a NONE map, put in kd order with their reach as
   cskGpuPhotonMapDownload puts them) are copied between the devices by unified addressing, then
   this map's acceleration structure is built over them; into an IAS or GAS map they keep the
   other map's order and box. It takes the other map's generation. Refusals and failures as
   cskGpuPhotonMapUpload's, but one on the other device, as cskGpuPhotonMapDownload's there,
   leaves both maps as they were; either's is this map's device's error. The other map must
   not be built, uploaded, copied into or cleared meanwhile. xpu builds on one GPU and copies
   the map to the others and to the CPU. */
CSK_API bool cskGpuPhotonMapCopyFrom(CSKGpuPhotonMap map, CSKGpuPhotonMap from) CSK_NOEXCEPT;
/* Frees what the map holds and forgets its generation. It queues no work and does not wait
   itself; the free it calls may (cudaFree, the default, "may perform implicit
   synchronization"). */
CSK_API void cskGpuPhotonMapClear(CSKGpuPhotonMap map) CSK_NOEXCEPT;
/* No CUDA call; valid until the next upload, copy, build or clear. */
CSK_API bool cskGpuPhotonMapGetData(CSKGpuPhotonMap map, CSKGpuPhotonMapData* data) CSK_NOEXCEPT;

typedef struct CSKGpuBeamMapImpl* CSKGpuBeamMap;

typedef struct CSKGpuBeamMapData {
    const CSKBeamHeader* headers; /* device memory, as CSKBeamMapData's */
    const void* records;
    const CSKPhotonTime* times; /* a timed pass's, with their widths, else NULL */
    uint32_t count;
    uint32_t record_bytes;
    uint32_t generation; /* the CPU map's last uploaded, a device build's own, or 0 */
    uint64_t handle;     /* the OptixTraversableHandle; 0 with NONE or when empty */
    /* IAS or GAS: the structure's primitives, a csk::beam::GpuPiece each, the beams cut 8 widths
       long (BeamMapView::hit); NULL with NONE */
    const void* pieces;
    CSKPixelFootprint pixel_footprint; /* the beams' */
} CSKGpuBeamMapData;

/* An empty beam map on a GPU device; unsupported without beams (cskDeviceSupports "beams"). */
CSK_API CSKGpuBeamMap cskNewGpuBeamMap(CSKDevice gpu, const CSKGpuMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainGpuBeamMap(CSKGpuBeamMap map) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuBeamMap(CSKGpuBeamMap map) CSK_NOEXCEPT;
/* Copies a CPU beam map (any CPU device's) to the device, cuts its beams there under its pixel
   footprint into pieces 8 widths long (48 B a piece) and builds the acceleration structure over
   their boxes, or under NONE a kd tree of them for cskGpuBeamMapFindPairs (24 B a piece); it
   waits for the work. Generations, failures, an empty map and OptiX's GAS limit, on the pieces,
   as cskGpuPhotonMapUpload's (under NONE, INT_MAX). Until the structure is built it holds
   the pieces' boxes (24 B a piece), two counts a beam (16 B) and CUB's scratch, and under NONE
   the pieces a second time, their centres (24 B a piece) and their kd order's scratch (about
   31 B a piece, and CUB's own). The CPU map must not be built or cleared meanwhile. */
CSK_API bool cskGpuBeamMapUpload(CSKGpuBeamMap map, CSKBeamMap cpu) CSK_NOEXCEPT;
/* As cskGpuPhotonMapClear. */
CSK_API void cskGpuBeamMapClear(CSKGpuBeamMap map) CSK_NOEXCEPT;
/* No CUDA call; valid until the next upload, build or clear. */
CSK_API bool cskGpuBeamMapGetData(CSKGpuBeamMap map, CSKGpuBeamMapData* data) CSK_NOEXCEPT;

/* ------------------------------------------------------------------ guides */

/* cskGpuGuideUpload's parts */
#define CSK_GPU_GUIDE_EMISSION 1u /* what csk::guide::sample and aim read */
#define CSK_GPU_GUIDE_FEEDBACK 2u /* the cells csk::guide::credit adds to, a table a channel */
/* With the emission, a Pairs guide's visibility [CK20 eq. 6], for cskGpuGuideUpdate: 16 B a cell
   and the fold's scratch */
#define CSK_GPU_GUIDE_VISIBILITY 4u

typedef struct CSKGpuGuideImpl* CSKGpuGuide;

/* A CPU guide's copy on a GPU device, or a guide built there (cskGpuGuideBuild). The CPU guides it
   takes may be any CPU device's. */
CSK_API CSKGpuGuide cskNewGpuGuide(CSKDevice gpu) CSK_NOEXCEPT;
CSK_API void cskRetainGpuGuide(CSKGpuGuide guide) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuGuide(CSKGpuGuide guide) CSK_NOEXCEPT;
/* Copies `parts` of cpu, and syncs the stream. The emission is copied when cpu's generation is
   not the one it copied last; the feedback tables are allocated and zeroed when cpu's
   n_feedback is not theirs, with a host copy of both for cskGpuGuideCollect, which the
   device's parent, if any, accounts for; after a build, reset or load of cpu that keeps the
   count, cskGpuGuideDiscard drops the credits made before it. The visibility is copied with the
   emission, or alone where the copy has the emission of cpu's generation and none; an emission
   copied without it drops the copy's. An upload with nothing to copy makes no CUDA call. A failed
   one leaves the parts it was copying empty, so a retry copies them. */
CSK_API bool cskGpuGuideUpload(CSKGpuGuide guide, CSKGuide cpu, uint32_t parts) CSK_NOEXCEPT;
/* The copy as CSKGuideData, every pointer a device pointer; its generation is the emission's
   (0: none). No CUDA call. */
CSK_API bool cskGpuGuideGetData(CSKGpuGuide guide, CSKGuideData* data) CSK_NOEXCEPT;
/* Adds the feedback tables of `channels`, a set of 1u << CSKChannel, to cpu (cskGuideAddFeedback)
   and zeroes them, after the work queued on the stream before it, and syncs; credits from
   other work (other streams', or the stream's queued during the call) are the host's to order
   before or after it, else they may be zeroed uncollected. cpu has the tables' cell count (else
   CSK_ERROR_INVALID_ARGUMENT, with nothing changed). Any thread, during rendering too. With no
   tables or no channels, no CUDA call. On CSK_ERROR_DEVICE the credits collected may be lost. A
   built copy's first collect makes the tables' host copy, which the device's parent, if any,
   accounts for (CSK_ERROR_OUT_OF_MEMORY: nothing changed). */
CSK_API bool cskGpuGuideCollect(CSKGpuGuide guide, CSKGuide cpu, uint32_t channels) CSK_NOEXCEPT;
/* Zeroes the feedback tables on the stream, adding nothing (a restart's); no sync. With no
   tables, no CUDA call. */
CSK_API bool cskGpuGuideDiscard(CSKGpuGuide guide) CSK_NOEXCEPT;
/* cskGuideUpdate on the copy, for a host whose credits stay on the device: after the work queued
   on the stream before it, folds the feedback tables into the visibility and the table [CK20
   eqs. 6-7] and zeroes them, then syncs to read the table's integral, which the views take by
   value, so a view taken before it is stale. The copy's generation is then its own, which a
   later upload of the CPU guide replaces. The table is the CPU's fold of the same credits but
   for the order of one sum, in its last bits. A Power copy's does nothing, as the CPU's.
   Refused: pass < 1 (CSK_ERROR_INVALID_ARGUMENT); without an emission, or without a Pairs one's
   visibility and feedback tables of its cells (CSK_ERROR_INVALID_OPERATION). A failed update
   leaves the copy without emission and visibility. */
CSK_API bool cskGpuGuideUpdate(CSKGpuGuide guide, uint32_t pass) CSK_NOEXCEPT;
/* cskGuideBuild on the device, for a host whose guide stays there: every call first empties the
   copy, even with a CUDA error pending. desc's arrays are the host's, checked and refused as
   cskGuideBuild's; the pairs, or Power's arrays, are copied, and a Pairs guide's table of priors
   is made on the device (the CPU build's bit for bit) with its visibility and feedback tables
   zeroed, so it learns by cskGpuGuideUpdate. It syncs, and takes a generation of its own. A
   failed build leaves the copy empty. */
CSK_API bool cskGpuGuideBuild(CSKGpuGuide guide, const CSKGuideDesc* desc) CSK_NOEXCEPT;
/* cskGuideReset on the device: zeroes the visibility and feedback tables and remakes the table
   of priors, then syncs; a new generation. Refused, and failing, as cskGpuGuideUpdate. A Power
   copy's takes only the generation. */
CSK_API bool cskGpuGuideReset(CSKGpuGuide guide) CSK_NOEXCEPT;

/* ---------------------------------------------------------------- deposits */

typedef struct CSKGpuDepositsDesc {
    uint32_t size;
    uint32_t slots;        /* a wave's photons, slot i photon i's: at most INT_MAX (CUB's) */
    uint32_t record_bytes; /* the host's payload per deposit, as CSKPassDesc's */
    bool timed;            /* every deposit has a CSKPhotonTime */
    uint64_t capacity;     /* the store's deposits, at most 2^32 - 1; 0: slots */
} CSKGpuDepositsDesc;

static inline void cskGpuDepositsDescInit(CSKGpuDepositsDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

/* Where the host's device code leaves a wave's deposits (csk::gpu::DepositSlots): slot i's
   node, record and time, and stored[i] = 1 once it holds one. Device pointers. */
typedef struct CSKGpuDepositSlots {
    CSKPhotonHeader* nodes;
    void* records;        /* NULL without records */
    CSKPhotonTime* times; /* a timed store's, else NULL */
    uint8_t* stored;
    uint32_t n;
} CSKGpuDepositSlots;

/* The store: count deposits in compaction order. Device pointers. */
typedef struct CSKGpuDepositArrays {
    uint32_t size;
    const CSKPhotonHeader* nodes;
    const void* records;        /* NULL without records */
    const CSKPhotonTime* times; /* a timed store's, else NULL */
    uint32_t count;
    uint32_t record_bytes;
} CSKGpuDepositArrays;

typedef struct CSKGpuDepositsImpl* CSKGpuDeposits;

/* A wave's deposit slots, their flags zeroed, and the store Compact appends them to; the
   device accounts for both and for CUB's scratch: per slot 29 B (node, flag and the select's
   4 B index), the record and 8 B if timed; per deposit of the capacity 24 B, the record and
   8 B if timed; and 4 B. Syncs. */
CSK_API CSKGpuDeposits cskNewGpuDeposits(CSKDevice gpu,
                                         const CSKGpuDepositsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainGpuDeposits(CSKGpuDeposits deposits) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuDeposits(CSKGpuDeposits deposits) CSK_NOEXCEPT;
/* The slots, which stay until the object's release. No CUDA call. */
CSK_API bool cskGpuDepositsGetSlots(CSKGpuDeposits deposits,
                                    CSKGpuDepositSlots* slots) CSK_NOEXCEPT;
/* Appends to the store, in slot order, the slots of [0, count) that are stored and whose
   position (timed: and t and h) is finite, as cskPassAppend keeps them, then zeroes their
   flags; after the work queued on the stream before it, and syncs. A wave abandoned before
   its Compact leaves its flags set: cskGpuDepositsClear before the next wave. Past the
   capacity (CSK_ERROR_CAPACITY, that wave's flags zeroed), or where the compaction fails, the
   store fails as a whole with that error, and Download and GetArrays fail likewise until
   Clear; Compact returns false, with the error the first time only, as cskPassAppend, and
   without it while cskGpuPhotonMapRunPasses traces a range it would retry, whose tracing the
   host may then stop. count 0 makes no CUDA call. */
CSK_API bool cskGpuDepositsCompact(CSKGpuDeposits deposits, uint32_t count) CSK_NOEXCEPT;
/* Appends the store to block `block` of a photon pass of any CPU device with the store's
   record_bytes and timing (cskPassAppend), through a host copy that the GPU device's parent,
   if any, accounts for and keeps; syncs. Then empties the store. Where the copy fails (the
   parent's budget, or CUDA), the store stays as it was, so a retry appends it. Where the
   pass refuses the append (its capacity or budget) or has failed already (false at once,
   without an error, as cskPassAppend), the store is dropped: a failed pass refuses every
   later append until it is taken. An empty store makes no CUDA call. */
CSK_API bool cskGpuDepositsDownload(CSKGpuDeposits deposits, CSKPass pass,
                                    uint32_t block) CSK_NOEXCEPT;
/* The store, valid until the next Compact, Download, Clear or cskGpuPhotonMapBuildDeposits. No
   CUDA call. */
CSK_API bool cskGpuDepositsGetArrays(CSKGpuDeposits deposits,
                                     CSKGpuDepositArrays* arrays) CSK_NOEXCEPT;
/* Empties the store, ends its failure and zeroes every slot's flag, on the stream; no sync. */
CSK_API bool cskGpuDepositsClear(CSKGpuDeposits deposits) CSK_NOEXCEPT;

/* Builds the map on the device over arrays.count deposits that device code left in device
   memory of the map's device, as a store holds them (cskGpuDepositsGetArrays, or the host's own
   append), queued on the device's stream before it or finished; it copies them, so the arrays
   stay the caller's, and waits for the work. The radius is the policy's, as cskPhotonMapBuild's:
   Global's (csk::radius::global) for every deposit; Deposited's, the deposit's own, where NaN
   or negative fails the build (CSK_ERROR_INVALID_ARGUMENT) and +inf finds within each query's
   radius, its box clamped as cskGpuPhotonMapUpload's; Knn's, of Np <= 64 neighbours, with
   timed deposits' widths; or, under NONE, PerQuery's. A position or a time that is not finite
   fails the build too. Under NONE, and for Knn's radii, the deposits are put in kd order:
   cskPhotonMapBuild's, but for the order within a leaf, the side of deposits equal along a
   split's axis, and where coordinates or extents are subnormal (which the CPU flushes to 0);
   a width and its radius are the CPU's but where neighbours tie, in distance at the last of the
   M + 1 it searches or in time at the last of the Np + 1 it keeps, or a time is subnormal (M
   the larger of 2 Np and the timed count's cube root). Until the build returns it holds,
   besides the map, a copy of the deposits' nodes (24 B a deposit) and times (8 B), under an IAS
   or GAS their kd order too (24 B), and the order's scratch (about 31 B a deposit, and CUB's
   own); then, where some are timed, the copy of the times, a flag byte a deposit and the widths'
   (M + Np + 2) x 8 B for each of up to about a quarter of the threads the GPU runs at once.
   Otherwise the map keeps the arrays' order, unsorted, for csk::optix's programs. It has a new
   generation of its own. Unless a CUDA error not the library's is pending (when it does nothing),
   it first empties the map, so the arrays must not be the map's own (cskGpuPhotonMapGetData's), and
   a refused or failed build leaves it empty and without a generation. Refused are Knn radii of more
   neighbours (CSK_ERROR_UNSUPPORTED: they need the CPU map), timed deposits under another policy,
   as cskPhotonMapBuild refuses them, and PerQuery radii under an IAS or GAS, as
   cskGpuPhotonMapUpload does (CSK_ERROR_UNSUPPORTED), and more deposits than OptiX's GAS holds
   with an acceleration structure, or than INT_MAX for a kd order (CSK_ERROR_CAPACITY). */
CSK_API bool cskGpuPhotonMapBuild(CSKGpuPhotonMap map, const CSKGpuDepositArrays* arrays,
                                  const CSKRadiusDesc* radius) CSK_NOEXCEPT;
/* The same over the store of deposits on the map's device, which a build then empties, as
   cskPhotonMapBuild takes its pass, keeping its memory for the next cskGpuDepositsCompact. A
   refused or failed build leaves the store as it was. Refused besides those above: deposits of
   another device and a store that has failed (its failure's error). */
CSK_API bool cskGpuPhotonMapBuildDeposits(CSKGpuPhotonMap map, CSKGpuDeposits deposits,
                                          const CSKRadiusDesc* radius) CSK_NOEXCEPT;
/* cskPhotonMapRunPasses on the device: photons [0, count) in as many builds as the store's
   capacity and the device's memory allow, each over a range [first, last) of them, in order.
   trace(user, first, last) queues the range's waves, each into the store's slots and then
   compacted (cskGpuDepositsCompact), the map is built over the store
   (cskGpuPhotonMapBuildDeposits), and use(user, first, last) reads it, its device work queued
   on the device's stream. Each range first empties the map and clears the store
   (cskGpuDepositsClear), the first range too, and the last range's map stays. trace and use
   are called with the map's CUDA context current, unless they changed it, and may call the
   store's and the map's functions. A store or a build that fails with CSK_ERROR_CAPACITY or
   CSK_ERROR_OUT_OF_MEMORY is retried over the first half of its range, traced again, while
   the range holds more than one photon; the store keeps the smaller range for later runs.
   Refused before either function runs: null deposits or functions, another device's
   deposits, and the radius and timing cskGpuPhotonMapBuildDeposits refuses. A failed run
   leaves the map empty and the store as the failure left it. Knn radii, splits and failures
   as cskPhotonMapRunPasses'. */
CSK_API bool cskGpuPhotonMapRunPasses(CSKGpuPhotonMap map, CSKGpuDeposits deposits,
                                      const CSKRadiusDesc* radius, uint64_t count,
                                      CSKPhotonRangeFunction trace, CSKPhotonRangeFunction use,
                                      void* user) CSK_NOEXCEPT;

/* ------------------------------------------------------------------- pairs */

/* Points that look a GPU photon map up (cskGpuPhotonMapFindPairs), in device memory of its
   device: count positions, three floats each, x_stride bytes apart; and where not NULL a radius
   each (csk::Query::r: > 0 clips each deposit's) and a camera time each (Query::time: < 0 none),
   a float r_stride and time_stride bytes apart. A stride of 0 is the item's own size; pointers
   and strides are multiples of 4. A store's deposits serve as they are, each clipped at its
   radius: x and r in CSKGpuDepositArrays.nodes, stride sizeof(CSKPhotonHeader). */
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

typedef struct CSKGpuPairsImpl* CSKGpuPairs;

/* A batch's pairs, in device memory: count pairs of two words, a query's index in the
   queries and a deposit's or beam's in the map (CSKGpuPhotonMapData's, CSKGpuBeamMapData's
   order), in no order. */
typedef struct CSKGpuPairsData {
    const uint32_t* pairs;
    uint32_t count;
} CSKGpuPairsData;

/* A buffer for the pairs cskGpuPhotonMapFindPairs and cskGpuBeamMapFindPairs find, of
   `capacity` pairs at first, which finds grow, 8 B a pair and 8 B for their count against the
   device's budget; and, made at its first find in a photon or beam map with an IAS or GAS, the
   library's OptiX pipeline that finds them in that kind of map, whose SBT records and launch
   params, about 260 B, the budget counts too. */
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice gpu, uint32_t capacity) CSK_NOEXCEPT;
CSK_API void cskRetainGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuPairs(CSKGpuPairs pairs) CSK_NOEXCEPT;
/* The last batch's pairs, valid until a later find passes its checks; none after a failed one.
   No CUDA call. */
CSK_API bool cskGpuPairsGetData(CSKGpuPairs pairs, CSKGpuPairsData* data) CSK_NOEXCEPT;

/* Finds every (query, deposit) pair that csk::gather visits for queries [0, count) of
   `queries`, each the Query of its x, r and time, under the Uniform kernel. The pairs come in
   batches of consecutive queries [first, last), as many as the buffer and the device's memory
   allow. After each batch is found, use(user, first, last) reads its pairs (cskGpuPairsGetData)
   in device work it queues on the device's stream, which the next batch's search follows. A
   batch without pairs skips use: a kernel over them would launch no blocks, which CUDA refuses.
   Each search waits for its pairs' count. use is called with the map's CUDA context current, unless
   use changed it.
   Under NONE a kernel finds the pairs by the kd walk. Under an IAS or GAS the library's OptiX
   module finds them over the map's GAS (csk::optix::gather, at OptiX's default register cap),
   which needs the device's OptiX context; a batch there holds at most 2^30 queries, an OptiX
   launch's most.
   A batch whose pairs outgrow the buffer grows it, to the larger of double and the batch's pairs,
   or to the batch's pairs alone where the memory refuses that, and is searched again; the old
   buffer is held until the new one is allocated. Where the budget or CUDA refuses the buffer, or
   the batch has more than 2^32 - 1 pairs, the batch's first half is searched instead, while it
   holds more than one query, and the pairs keep the smaller batch for later finds.
   Refused before use runs, changing nothing: null queries, pairs or use; pairs of another
   device; queries whose x is null where count > 0, or whose pointers or strides are not
   multiples of 4; and an IAS or GAS map whose geometry_flags disable its any-hit or lack
   REQUIRE_SINGLE_ANYHIT_CALL (CSK_ERROR_UNSUPPORTED). A find that fails after these checks
   leaves the pairs without a batch. The map must not change during the find. */
CSK_API bool cskGpuPhotonMapFindPairs(CSKGpuPhotonMap map, const CSKGpuQueries* queries,
                                      CSKGpuPairs pairs, CSKPhotonRangeFunction use,
                                      void* user) CSK_NOEXCEPT;

/* ------------------------------------------------------------------- picks */

/* A deposit's energy for a library pick: the sum over c < channels (1 to 4) of coeffs[c] times
   the float `offset` + 4c bytes into its record, e.g. RgbPhoton's flux under the host's
   RGB-to-luminance weights. */
typedef struct CSKRecordEnergy {
    uint32_t offset;
    uint32_t channels;
    float coeffs[4];
} CSKRecordEnergy;

/* What cskGpuPhotonMapPick takes beside its queries: arrays in device memory of the map's device,
   each element `stride` bytes from the last (0: its size), every pointer and stride a multiple of
   4. */
typedef struct CSKGpuPickDesc {
    uint32_t size;
    /* The pick's and the credits'. UNIFORM, the default, is CK20 6.1's CDF, energy / r^2, and its
       credits, but a box estimate: CK20 estimates with a smooth kernel, which a host gets by
       multiplying the pick by csk::kernel's CONE over UNIFORM weight at the deposit's clipped
       radius. CONE picks in proportion to the cone's estimate of the energy itself, so its
       variance there is 0, and over colours lower where the deposits' are alike (PLAN.md 44). */
    CSKKernel kernel;
    CSKRecordEnergy energy; /* the pick's weight */
    const float* u;         /* each query's uniform in [0, 1) (csk::Query::u) */
    uint32_t u_stride;
    uint32_t* index; /* out: the deposit picked (CSKGpuPhotonMapData's order), or 0xFFFFFFFF */
    uint32_t index_stride;
    float* scale; /* out: its scale (csk::Picked), 0 with none */
    uint32_t scale_stride;
    /* Visibility [CK20 5]: with credit and a guide's feedback, each query credits each deposit
       within its own radius, unclipped, credit times its weight there (the kernel at that radius,
       energy and time kernel) to the guide's Surface cell named by the uint32_t `guide_offset`
       bytes into its record (csk::guide::credit). Over the queries a deposit reaches, that totals
       its energy per unit query density, eq. 6's term, whatever the radii. NULL: no credits. */
    const float* credit;
    uint32_t credit_stride;
    uint32_t guide_offset;
    /* NULL, or a count in device memory: queries from *count on pick nothing and their outputs
       are not written, for a host whose queue's length is on the device; none from the queries'
       count on is read. */
    const uint32_t* count;
} CSKGpuPickDesc;

static inline void cskGpuPickDescInit(CSKGpuPickDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->kernel = CSK_KERNEL_UNIFORM;
}

typedef struct CSKGpuPicksImpl* CSKGpuPicks;

/* What a thread's picks need: made at its first pick in a map with an IAS or GAS, the library's
   OptiX pipeline (about 280 B against the device's budget). It may be released while its work
   is queued. */
CSK_API CSKGpuPicks cskNewGpuPicks(CSKDevice gpu) CSK_NOEXCEPT;
CSK_API void cskRetainGpuPicks(CSKGpuPicks picks) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuPicks(CSKGpuPicks picks) CSK_NOEXCEPT;

/* For each of queries [0, count), the Query of its x, r, time and u, csk::pick's one deposit, in
   proportion to the kernel at its clipped radius times its energy and time kernel [CK20 6.1], with
   the scale that turns its flux into the estimate; with credits, the visibility of every deposit
   within its own radius (csk::pick's seen). Every deposit in the radius is a candidate, as in
   CK20; a host that tests candidates (csk::Query) traces csk::optix::pick in its own programs.
   Queued on the device's stream without waiting, but for the first pick of a picks object in a
   map with an IAS or GAS, whose pipeline waits for the stream; so work the host queues after it
   reads the outputs, and the guide's feedback stays the host's to collect after the work. Under
   NONE, or in an empty map, a kernel picks by the kd walk; under an IAS or GAS, the library's
   OptiX module over the map's GAS (csk::optix::pick), which needs the device's OptiX context.
   The walk's pick is the CPU's; OptiX's any-hit order may pick another deposit for the same u,
   from the same distribution, and the credits are the same.
   Refused, changing nothing: null queries, desc or picks; picks or a guide of another device;
   queries as cskGpuPhotonMapFindPairs refuses them; a desc whose size is short, kernel unknown,
   channels not 1 to 4, or u, index or scale null where count > 0; energy or, with credits, the
   guide's cell beyond the record or not at a multiple of 4, and records whose size is not a
   multiple of 4, in a map with deposits; and an IAS or GAS map whose geometry_flags disable its
   any-hit or lack REQUIRE_SINGLE_ANYHIT_CALL (CSK_ERROR_UNSUPPORTED). The map, guide and arrays
   must stay as they are until the work is done. */
CSK_API bool cskGpuPhotonMapPick(CSKGpuPhotonMap map, const CSKGpuQueries* queries,
                                 const CSKGpuPickDesc* desc, CSKGpuGuide guide,
                                 CSKGpuPicks picks) CSK_NOEXCEPT;

/* ------------------------------------------------------------------- beams */

typedef struct CSKGpuBeamsDesc {
    uint32_t size;
    uint32_t slots;        /* a wave's beams, at first: 1 to INT_MAX (CUB's); grown as needed */
    uint32_t record_bytes; /* the host's payload per beam, as CSKPassDesc's */
    bool timed;            /* every beam has a CSKPhotonTime */
    uint64_t capacity;     /* the store's beams at first, at most 2^32 - 1; 0: slots */
} CSKGpuBeamsDesc;

static inline void cskGpuBeamsDescInit(CSKGpuBeamsDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

/* Where the host's device code appends a wave's beams (csk::gpu::BeamSlots): a beam takes slot
   i = (*count)++, an atomic add, if i < n, with keys[i] its place in the store. Device
   pointers. */
typedef struct CSKGpuBeamSlots {
    CSKBeamHeader* headers;
    void* records;        /* NULL without records */
    CSKPhotonTime* times; /* a timed store's, else NULL */
    uint64_t* keys;
    uint64_t* count; /* the wave's appends, past n too */
    uint32_t n;
} CSKGpuBeamSlots;

/* The store: count beams in key order. Device pointers. */
typedef struct CSKGpuBeamArrays {
    uint32_t size;
    const CSKBeamHeader* headers;
    const void* records;        /* NULL without records */
    const CSKPhotonTime* times; /* a timed store's, else NULL */
    uint32_t count;
    uint32_t record_bytes;
} CSKGpuBeamArrays;

typedef struct CSKGpuBeamsImpl* CSKGpuBeams;

/* A wave's beam slots, none appended, and the store Compact appends them to, each grown as it
   needs. The device accounts for both and for CUB's scratch: per slot 64 B (header, key, the
   sort's key and two 4 B indices, and the select's index), the record and 8 B if timed, and the
   sort's scratch, about 12 B; per beam of the store's capacity 36 B, the record and 8 B if
   timed; and 12 B. Syncs. */
CSK_API CSKGpuBeams cskNewGpuBeams(CSKDevice gpu, const CSKGpuBeamsDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainGpuBeams(CSKGpuBeams beams) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuBeams(CSKGpuBeams beams) CSK_NOEXCEPT;
/* The slots, which stay until a Compact grows them or the object's release. No CUDA call. */
CSK_API bool cskGpuBeamsGetSlots(CSKGpuBeams beams, CSKGpuBeamSlots* slots) CSK_NOEXCEPT;
/* Appends the wave's beams to the store in key order (keys equal: any order), those whose ends
   (timed: and t and h) are finite, as cskPassAppend keeps them, growing the store by doubling
   where they do not fit; then no beam is appended; after the work queued on the stream before
   it, and syncs. A wave that appended more beams than its slots keeps none: the slots grow to
   hold it (at least doubling, at most INT_MAX), and the call fails with CSK_ERROR_CAPACITY (to
   CSKDeviceDesc.error as CSK_SEVERITY_WARNING), for the host to take the slots again and append
   the wave anew. A growth holds the old arrays and the new until it returns. A refused
   allocation, a store past 2^32 - 1 beams or a wave of more than INT_MAX fails the call with
   CSK_ERROR_OUT_OF_MEMORY and changes nothing: the host may Compact again after a refusal or,
   when the store is full, after a Download or build; or Clear. */
CSK_API bool cskGpuBeamsCompact(CSKGpuBeams beams) CSK_NOEXCEPT;
/* Appends the store to block `block` of a beam pass of any CPU device with the store's
   record_bytes and timing, as cskGpuDepositsDownload does a photon store, then empties it. */
CSK_API bool cskGpuBeamsDownload(CSKGpuBeams beams, CSKPass pass, uint32_t block) CSK_NOEXCEPT;
/* The store, valid until the next Compact, Download, Clear or cskGpuBeamMapBuildBeams. No CUDA
   call. */
CSK_API bool cskGpuBeamsGetArrays(CSKGpuBeams beams, CSKGpuBeamArrays* arrays) CSK_NOEXCEPT;
/* Empties the store and drops the wave's appends, on the stream; no sync. */
CSK_API bool cskGpuBeamsClear(CSKGpuBeams beams) CSK_NOEXCEPT;

/* Builds the map on the device over arrays.count beams in device memory of the map's device,
   as cskGpuPhotonMapBuild takes deposits: copied in their order, a timed pass's times with
   each timed beam's width as cskBeamMapBuild sets it from the desc's np and max_radius, then
   their pieces and acceleration structure as cskGpuBeamMapUpload's under the desc's pixel
   footprint, waiting for the work, with a generation of its own. Refusals and failures as
   cskBeamMapBuild's for its beams and max_radius, a time that is not finite refused too, and as
   cskGpuPhotonMapBuild's for the map (a timed pass's beams go in a kd order: at most INT_MAX). The
   widths are the CPU's bit for bit but where a time, a time difference or a squared distance is
   subnormal, where a further neighbour lies as near as an ulp or two of the M-th (each build keeps
   it by its own order), or where one whose radius is below its coordinates' rounding lies that near
   the search's radius (docs/conventions.md, GPU, Bits). Until the widths are set it holds, besides
   the map, the beams' midpoints (24 B a beam), their kd order's scratch (about 31 B a beam, and
   CUB's own), a tree's boxes (24 B) and (M + Np + 1) x 8 B for each of up to about a quarter of the
   threads the GPU runs at once (M the larger of 2 Np and the timed count's cube root). */
CSK_API bool cskGpuBeamMapBuild(CSKGpuBeamMap map, const CSKGpuBeamArrays* arrays,
                                float max_radius) CSK_NOEXCEPT;
/* The same over the beam store on the map's device, which a build empties, as
   cskGpuPhotonMapBuildDeposits a photon store. */
CSK_API bool cskGpuBeamMapBuildBeams(CSKGpuBeamMap map, CSKGpuBeams beams,
                                     float max_radius) CSK_NOEXCEPT;

/* Camera windows that look a GPU beam map up (cskGpuBeamMapFindPairs): count CSKBeamQuery in
   device memory of the map's device, stride bytes apart (0: sizeof(CSKBeamQuery)), so a host may
   keep each at the head of its own record; the pointer and stride multiples of 4. */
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

/* As cskGpuPhotonMapFindPairs, for every (query, beam) pair cskBeamMapGather would visit: each
   beam the query's window meets (csk::beam::hit) whose time kernel is > 0, once, a pair's second
   word the beam's index in CSKGpuBeamMapData's order; a host's kernel takes the visit's hit and
   time weight from csk::BeamMapView::visit. A query cskBeamMapGather refuses finds none.
   The library finds them by a walk of the pieces' kd tree under NONE, else by its OptiX module,
   which needs the device's OptiX context. Refused before use runs, changing nothing: as
   cskGpuPhotonMapFindPairs' refusals, for queries whose pointer is null where count > 0 or whose
   stride is below sizeof(CSKBeamQuery) but 0. */
CSK_API bool cskGpuBeamMapFindPairs(CSKGpuBeamMap map, const CSKGpuBeamQueries* queries,
                                    CSKGpuPairs pairs, CSKPhotonRangeFunction use,
                                    void* user) CSK_NOEXCEPT;

/* -------------------------------------------------------------- cull masks */

/* A cull mask (cskNewCullMask) whose bits are on the GPU device, for the host's device code:
   csk::CullMaskView marks and tests there as on the CPU. 512 KiB against the device's budget. */
typedef struct CSKGpuCullMaskImpl* CSKGpuCullMask;

/* cskNewCullMask's cells and radius, none marked. Syncs. */
CSK_API CSKGpuCullMask cskNewGpuCullMask(CSKDevice gpu, float radius) CSK_NOEXCEPT;
CSK_API void cskRetainGpuCullMask(CSKGpuCullMask mask) CSK_NOEXCEPT;
CSK_API void cskReleaseGpuCullMask(CSKGpuCullMask mask) CSK_NOEXCEPT;
/* Unmarks every cell, on the stream; no sync. */
CSK_API bool cskGpuCullMaskClear(CSKGpuCullMask mask) CSK_NOEXCEPT;
/* Device memory, valid while the mask lives. No CUDA call. */
CSK_API bool cskGpuCullMaskGetData(CSKGpuCullMask mask, CSKCullMaskData* data) CSK_NOEXCEPT;

CSK_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif
