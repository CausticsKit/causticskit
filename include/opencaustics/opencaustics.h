/* OpenCaustics runtime: the C ABI (C99). Builds, learning, memory, errors and
   threads; lookups, warps and MIS are the core's C++ headers (core.h). Every object
   keeps its device alive and reports errors on it.

   Threads: appends, credits and lookups may come from any thread during rendering;
   builds, clears, updates, resets, stores and loads run between passes. The runtime's
   tasks run with flush-to-zero and denormals-are-zero, so builds do not depend on who
   schedules them; lookups (the core's, ocPhotonMapGather, ocBeamMapGather) run in the
   calling thread's floating-point mode, so a host that wants mr-sanders' bits renders
   with FTZ/DAZ set, as it does. */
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
    OC_ERROR_OUT_OF_MEMORY,    /* the budget, the memory callback or the allocator refused */
    OC_ERROR_CAPACITY,         /* a pass outgrew its capacity and failed as a whole, or a GPU
                                  map was given more deposits or beams than OptiX's GAS holds */
    OC_ERROR_UNSUPPORTED,      /* not in this build, or a combination v1 refuses */
    OC_ERROR_VERSION_MISMATCH, /* the host was compiled against another view layout or OptiX ABI */
    OC_ERROR_DEVICE /* a CUDA or OptiX call failed, or a CUDA error not the library's was pending
                       (opencaustics_gpu.h); the message names the call and its result */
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

/* OIDN's maxMemoryMB -1: the library picks the budget. On the CPU that is max(physical RAM / 4,
   1 GiB), mr-sanders' rule (lens_effects.cpp), and 1 GiB where RAM cannot be read (this
   version reads it on Linux only). A GPU device takes its CUDA device's free memory
   (cudaMemGetInfo) less 256 MiB (mr-sanders gpu/device.h kMemoryReserve), plus what it holds,
   so that its room is the free memory less 256 MiB; it refuses with OC_ERROR_OUT_OF_MEMORY
   where no more than 256 MiB is free, as mr-sanders' guiding fit does (path_pool.cpp
   fit_add). */
#define OC_MEMORY_BUDGET_AUTO INT64_C(-1)

typedef struct OCDeviceDesc {
    uint32_t size;         /* sizeof(OCDeviceDesc), so fields can be appended */
    uint32_t view_version; /* OC_VIEW_VERSION */
    uint32_t threads;      /* the default backend's worker cap, at most INT_MAX; 0: all */
    /* The bytes the device may hold ("memory.bytes"): OC_MEMORY_BUDGET_AUTO (the default),
       0 for unlimited, or a limit; below -1, ocNewDevice fails with OC_ERROR_INVALID_ARGUMENT. */
    int64_t memory_budget;
    OCErrorFunction error;
    void* error_user;
    OCMemoryFunction memory;
    void* memory_user;
    /* Null: the default backend. A beam map's BVH build runs on Embree's own tasking
       either way (TBB workers for a TBB Embree), confined only by the default TBB
       backend's arena; a dispatcher host that needs it confined passes an rtc_device
       created with "threads=N" (OCBeamMapDesc). */
    OCDispatchFunction dispatch;
    void* dispatch_user;
} OCDeviceDesc;

static inline void ocDeviceDescInit(OCDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = OC_VIEW_VERSION;
    d->memory_budget = OC_MEMORY_BUDGET_AUTO;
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
   it. With a null device, the thread's last failed ocNewDevice or ocNewGpuDevice (Embree's
   and OIDN's model), its message valid until the thread's next ocGetDeviceError(NULL). Out of
   memory, an error may have reached only desc->error. */
OC_API OCError ocGetDeviceError(OCDevice device, const char** message) OC_NOEXCEPT;

/* Whether this build has a feature: "beams", "gpu", "tbb". */
OC_API bool ocDeviceSupports(OCDevice device, const char* feature) OC_NOEXCEPT;

/* The budget as OCDeviceDesc.memory_budget takes it (OC_MEMORY_BUDGET_AUTO reads the RAM, or
   a GPU device's free memory, again), from any thread at any time, as OIIO's max_memory_MB:
   it applies to later reservations. Bytes already held stay held; above the budget, every
   reservation is refused until releases bring them under. False with
   OC_ERROR_INVALID_ARGUMENT below -1; on a GPU device, AUTO fails as opencaustics_gpu.h's
   calls do, the budget left as it was. */
OC_API bool ocDeviceSetMemoryBudget(OCDevice device, int64_t bytes) OC_NOEXCEPT;

/* A counter or timing by name (OSL's stat: attributes): "memory.bytes", the bytes held
   against the budget now, and "memory.budget", the budget in bytes (0: unlimited); summed
   over the device's life, "device.dispatches" (parallel loops run on the dispatcher or the
   default backend), "pass.failed" (passes that failed), and of the builds that succeeded,
   "photon_map.deposits", "beam_map.beams", "beam_map.build_seconds",
   "guide.build_seconds" and "photon_map.build_seconds", the sum of its phases'
   "photon_map.<phase>_seconds": take (the pass's segments indexed, or copied where its run
   table would not fit), copy (deposits into nodes, with a Global or PerQuery radius), top
   (the parallel split levels), bottom (the subtrees below them, with their records and
   times in node order and, but for Knn, their reach), payload (the top levels' records and
   times), radius (Knn's) and reach (the rest of it). False for another name. */
OC_API bool ocDeviceGetStat(OCDevice device, const char* name, double* value) OC_NOEXCEPT;

/* ------------------------------------------------------------------ passes */

/* A deposit as the library stores it (oc::PhotonNode): the host sets pos, host_bits
   and, for the Deposited policy, radius; the build sets the rest. */
typedef struct OCPhotonHeader {
    float pos[3];
    float radius;
    float oc_reserved;
    uint16_t oc_reserved2;
    uint16_t host_bits;
} OCPhotonHeader;

/* A beam segment and its kernel radius (oc::beam::Header): the host sets p0, p1, radius
   and host_bits; the build sets oc_reserved. The radius is >= 0 and each end +- radius
   within +-1.844e18, Embree's range; a beam map refuses others. */
typedef struct OCBeamHeader {
    float p0[3];
    float p1[3];
    float radius;
    uint16_t oc_reserved;
    uint16_t host_bits;
} OCBeamHeader;

/* A timed deposit's path time and kernel half width, fractions of the shutter
   (oc::PhotonTime). The host leaves h below 1 where the path met something that moves,
   and the build sets it; h = 1 is the whole shutter. */
typedef struct OCPhotonTime {
    float t;
    float h;
} OCPhotonTime;

typedef enum OCPassKind { OC_PASS_PHOTONS = 0, OC_PASS_BEAMS } OCPassKind;

typedef struct OCPassDesc {
    uint32_t size;
    OCPassKind kind;
    /* The host's payload per deposit; 0 for none. Built maps keep the records in arrays
       aligned as malloc's, for any fundamental type (alignof(max_align_t): 16 on x86-64
       Linux, 8 with MSVC or on Apple arm64), which is all a record may need. */
    uint32_t record_bytes;
    bool timed; /* every deposit has an OCPhotonTime */
    /* Deposits (beams: segments), or 0 to derive it once, at ocNewPass, so that the pass and
       its photon build fit in the budget's headroom then (budget - "memory.bytes"): the
       headroom over 3 x (header + record_bytes + 8 if timed) bytes, a deposit's peak: the
       pass holds under twice its bytes (16 B an append), and its build adds the map. At most
       2^32 - 1, the most a build takes. A photon build's later steps peak lower, Knn's
       scratch included up to knn 500 (PLAN.md 7). Not set aside: memory the device takes
       after ocNewPass, Knn's scratch past knn 500, and a beam map's BVH and time widths. The
       BVH's bytes depend on the beams, so a beam pass filled to its derived capacity can
       fail its build (OC_ERROR_OUT_OF_MEMORY) at any record size, oc::RgbBeam's included
       (PLAN.md 7). Unlimited under an unlimited budget. */
    int64_t capacity;
} OCPassDesc;

static inline void ocPassDescInit(OCPassDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

typedef struct OCPassImpl* OCPass;

OC_API OCPass ocNewPass(OCDevice device, const OCPassDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainPass(OCPass pass) OC_NOEXCEPT;
OC_API void ocReleasePass(OCPass pass) OC_NOEXCEPT;

/* Appends n deposits to block `block`: n headers (OCPhotonHeader or OCBeamHeader), n
   records of record_bytes, and n times for a timed pass. Any thread, one at a time per
   block; a build takes the blocks in increasing index order, so the result does not
   depend on threads. Deposits with a non-finite position (a beam: either end) or, in a
   timed pass, a non-finite t or h are dropped. Past the capacity or the memory budget
   the pass fails as a whole (PLAN.md 7): false, the error set unless
   ocPhotonMapRunPasses will retry, and every later append does nothing but return
   false. A build takes the deposits, failed or not, unless it refuses its arguments
   (see ocPhotonMapBuild). */
OC_API bool ocPassAppend(OCPass pass, uint32_t block, const void* headers, const void* records,
                         const OCPhotonTime* times, uint32_t n) OC_NOEXCEPT;
/* The deposits the pass holds: neither dropped nor in a failing append, nor in any append
   after it fails. For PLAN.md 7's retry after OC_ERROR_CAPACITY, n x capacity / needed, the
   host counts the deposits it offered (needed) and takes min(ocPassCapacity, 2^32 - 1) as
   the capacity. After OC_ERROR_OUT_OF_MEMORY that factor does not shrink the pass to fit,
   and the host doesn't count the pass. */
OC_API int64_t ocPassCount(OCPass pass) OC_NOEXCEPT;
OC_API bool ocPassFailed(OCPass pass) OC_NOEXCEPT;
/* OCPassDesc.capacity, or the one derived at ocNewPass (0: no headroom then), which a later
   budget change leaves as it is; INT64_MAX if unlimited. A build takes at most 2^32 - 1
   deposits and fails with OC_ERROR_CAPACITY past them, whatever the capacity. */
OC_API int64_t ocPassCapacity(OCPass pass) OC_NOEXCEPT;

/* ------------------------------------------------------------- photon maps */

/* Knn: a deposit with fewer than knn others within max_radius gets max_radius, which at
   its default (FLT_MAX) is infinite, as mr-sanders: hosts pass the scene's radius.
   Deposited: a radius of 0 is never found; NaN or negative fails the build with
   OC_ERROR_INVALID_ARGUMENT. An infinite radius (Knn's default, or a deposited +inf) is
   found by every query with r > 0, its kernel radius r (oc::kernel_radius); a query
   without a radius gives it weight 0, so neither gather nor pick finds it. */
typedef enum OCRadiusPolicy {
    OC_RADIUS_KNN = 0,   /* distance to the knn-th nearest deposit, at most max_radius */
    OC_RADIUS_GLOBAL,    /* oc::radius::global(r0, alpha, pass, dims) for every deposit */
    OC_RADIUS_PER_QUERY, /* none: each query's radius, which must be > 0 (CPU) */
    OC_RADIUS_DEPOSITED  /* the radius the host wrote at the deposit */
} OCRadiusPolicy;

typedef struct OCRadiusDesc {
    uint32_t size;
    OCRadiusPolicy policy;
    uint32_t knn;     /* Knn: Np (16) */
    float max_radius; /* Knn: the cap, e.g. the scene's radius; also the time search's */
    float r0;         /* Global */
    float alpha;      /* Global (2/3) */
    uint32_t pass;    /* Global: 0 for the first */
    uint32_t dims;    /* Global: 2 on surfaces and along rays [PPB11 4], 3 at points in volumes */
} OCRadiusDesc;

static inline void ocRadiusDescInit(OCRadiusDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->knn = 16;
    d->max_radius = 3.40282347e38f;
    d->alpha = 2.0f / 3.0f;
    d->dims = 2;
}

typedef struct OCPhotonMapImpl* OCPhotonMap;

typedef struct OCPhotonMapData {
    const OCPhotonHeader* nodes; /* kd order */
    const void* records;         /* the host's, in the same order */
    const OCPhotonTime* times;   /* a timed pass's, else null */
    uint32_t count;
    uint32_t record_bytes;
    /* 0 at first; every ocPhotonMapBuild, refused or failed too, and ocPhotonMapClear takes a
       larger one that no other map or guide has had, until their shared count wraps at 2^32 */
    uint32_t generation;
} OCPhotonMapData;

OC_API OCPhotonMap ocNewPhotonMap(OCDevice device) OC_NOEXCEPT;
OC_API void ocRetainPhotonMap(OCPhotonMap map) OC_NOEXCEPT;
OC_API void ocReleasePhotonMap(OCPhotonMap map) OC_NOEXCEPT;

/* Builds over a photon pass's deposits, taking them: the pass is left empty for reuse.
   Every call first empties the map, so a refused or failed build leaves it empty and
   returns false with the error set. Refused arguments leave the pass unchanged: a null
   pass, another device's or a beam pass, an invalid desc, and timed deposits with any
   policy but Knn (v1 defines no other; OC_ERROR_UNSUPPORTED). A failed pass, a refused
   deposit (OCRadiusPolicy) or a refused allocation fails the build after the deposits
   are taken. A standalone host retries a build that failed with OC_ERROR_CAPACITY or
   OC_ERROR_OUT_OF_MEMORY over half the photons where PLAN.md 7's n x capacity / needed
   does not apply (ocPassCount): after OC_ERROR_OUT_OF_MEMORY, or without a count of the
   deposits offered. Halving needs neither; ocPhotonMapRunPasses does it. */
OC_API bool ocPhotonMapBuild(OCPhotonMap map, OCPass pass, const OCRadiusDesc* radius) OC_NOEXCEPT;

/* The host's work on photons [first, last) of a run. */
typedef void (*OCPhotonRangeFunction)(void* user, uint64_t first, uint64_t last);

/* Photons [0, count) in as many builds as the pass's capacity and the memory budget allow
   (PLAN.md 7), each over a range [first, last) of them, in order: trace(user, first, last)
   deposits the range's photons in the pass, from any threads, the map is built over them,
   and use(user, first, last) reads it, e.g. adds its gathers to the host's sums; the next
   range empties it first, and the last range's stays. A build that fails with
   OC_ERROR_CAPACITY or OC_ERROR_OUT_OF_MEMORY is retried over the first half of its
   range, traced again, while the range holds more than one photon; the pass keeps the
   smaller range for later runs. Only radii the stored set does not set are split so
   (PerQuery, Global, Deposited): a Knn radius grows as fewer photons are stored, so a Knn
   run, timed ones included, is one build over [0, count) that fails as a whole. A
   refused argument leaves the pass unchanged and calls neither function; any other
   failure ends the run. Either returns false with the error set and the map empty. A
   failure the run retries is no thread's error: it reaches OCDeviceDesc.error once, as
   OC_SEVERITY_WARNING, and the append that met it returns false without an error. The
   functions run on the calling thread and must not throw: if one does, the run ends as a
   failure. */
OC_API bool ocPhotonMapRunPasses(OCPhotonMap map, OCPass pass, const OCRadiusDesc* radius,
                                 uint64_t count, OCPhotonRangeFunction trace,
                                 OCPhotonRangeFunction use, void* user) OC_NOEXCEPT;

/* Empties the map and frees its arrays, at a new generation: what every build does first,
   with no pass or radius. A null map is ignored. */
OC_API void ocPhotonMapClear(OCPhotonMap map) OC_NOEXCEPT;

/* What the core's PhotonMapView reads, valid until the next build or clear; its box comes
   from ocPhotonMapGetBounds. */
OC_API bool ocPhotonMapGetData(OCPhotonMap map, OCPhotonMapData* data) OC_NOEXCEPT;
/* The box of the deposits' positions, PhotonMapView's lo and hi, where a lookup starts;
   lo > hi for an empty map. */
OC_API bool ocPhotonMapGetBounds(OCPhotonMap map, float lo[3], float hi[3]) OC_NOEXCEPT;

typedef enum OCKernel { OC_KERNEL_CONE = 0, OC_KERNEL_UNIFORM } OCKernel;

/* oc::Query */
typedef struct OCQuery {
    float x[3];
    float u;
    float r;
    float time;
} OCQuery;

typedef void (*OCGatherFunction)(void* user, uint32_t index, float weight);

/* oc::gather, not inlined: for bindings and tests. */
OC_API bool ocPhotonMapGather(OCPhotonMap map, const OCQuery* query, OCKernel kernel,
                              OCGatherFunction visit, void* user) OC_NOEXCEPT;

/* -------------------------------------------------------------- cull masks */

/* Photon culling [Kern et al. 2023 sec. 3.7]: 2^22 hash cells, a bit each, marked around
   the points where photons will be collected, before the photons are stored, so a pass
   keeps only those a lookup can find; cull.h says where that is valid. It leaves the
   estimate unchanged only for radii the stored set does not set (PerQuery, Global,
   Deposited), never for Knn. The bits are 512 KiB against the budget. */
typedef struct OCCullMaskImpl* OCCullMask;

/* What the core's oc::CullMaskView reads. */
typedef struct OCCullMaskData {
    uint32_t* bits; /* 2^22, set by relaxed atomic ORs */
    float inv_cell; /* 1 / the cells' edge */
} OCCullMaskData;

/* Cells of edge 2 x radius, Kern's for lookups of radius up to `radius`, which is finite
   and > 0 (a wider ball marks more cells); none marked. */
OC_API OCCullMask ocNewCullMask(OCDevice device, float radius) OC_NOEXCEPT;
OC_API void ocRetainCullMask(OCCullMask mask) OC_NOEXCEPT;
OC_API void ocReleaseCullMask(OCCullMask mask) OC_NOEXCEPT;
/* Unmarks every cell; between passes, as builds run. */
OC_API bool ocCullMaskClear(OCCullMask mask) OC_NOEXCEPT;
/* Valid while the mask lives. */
OC_API bool ocCullMaskGetData(OCCullMask mask, OCCullMaskData* data) OC_NOEXCEPT;
/* oc::CullMaskView's mark, from any thread, and keeps, not inlined: for bindings and tests.
   Without a mask, keeps is true, as the default view's. */
OC_API bool ocCullMaskMark(OCCullMask mask, const float x[3], float r) OC_NOEXCEPT;
OC_API bool ocCullMaskKeeps(OCCullMask mask, const float x[3]) OC_NOEXCEPT;

/* ------------------------------------------------------------------ guides */

typedef enum OCGuideKind { OC_GUIDE_POWER = 0, OC_GUIDE_PAIRS } OCGuideKind;

typedef struct OCEmitter {
    uint32_t light;    /* the host's id */
    uint32_t infinite; /* nonzero for an infinite light */
} OCEmitter;

typedef struct OCCaster {
    uint32_t id; /* the host's id, which a Pairs photon's first hit must be */
    float center[3];
    float radius;
} OCCaster;

typedef struct OCGuideDesc {
    uint32_t size;
    OCGuideKind kind;
    const OCEmitter* emitters;
    uint32_t n_emitters;
    const OCCaster* casters; /* Pairs */
    uint32_t n_casters;
    /* Pairs: a prior weight per (emitter, caster), emitter-major, e.g. from
       oc::guide::ck20_prior; a pair whose share is 0 in float is left out of
       OCGuideData.pairs. Power: a power per emitter. Finite, >= 0, not all 0. */
    const float* weights;
    uint32_t tile_res; /* Pairs: a pair's tile is tile_res^2 cells; 0: 16 */
} OCGuideDesc;

static inline void ocGuideDescInit(OCGuideDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

/* oc::guide::Pair */
typedef struct OCGuidePair {
    uint32_t light;
    uint32_t target;
    float center[3];
    float radius;
    float prior;
    uint32_t infinite;
} OCGuidePair;

/* What oc::guide::GuideView and FeedbackView read, valid until the next build, update,
   reset or load. */
typedef struct OCGuideData {
    OCGuideKind kind;
    const OCGuidePair* pairs;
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
       (oc::guide::credit, ocGuideAddFeedback), so a sum does not depend on its order;
       mr-sanders' wrap at 2^64 (PLAN.md 6) */
    uint64_t* feedback_surface;
    uint64_t* feedback_beam;
    uint32_t n_feedback;
    /* 0 at first; every build, update and reset, and a load that succeeds, takes a larger
       one that no other guide or map has had, until their shared count wraps at 2^32 */
    uint32_t generation;
} OCGuideData;

typedef enum OCChannel { OC_CHANNEL_SURFACE = 0, OC_CHANNEL_BEAM } OCChannel;

typedef struct OCGuideImpl* OCGuide;

OC_API OCGuide ocNewGuide(OCDevice device) OC_NOEXCEPT;
OC_API void ocRetainGuide(OCGuide guide) OC_NOEXCEPT;
OC_API void ocReleaseGuide(OCGuide guide) OC_NOEXCEPT;

/* Every call first empties the guide, so a refused or failed build leaves it empty and
   returns false with the error set. Pairs whose cells would exceed the memory budget are
   refused, and the host falls back to Power (PLAN.md 7). */
OC_API bool ocGuideBuild(OCGuide guide, const OCGuideDesc* desc) OC_NOEXCEPT;
/* Before photon pass k >= 1: folds every credit so far into the table [CK20 eqs. 6-7],
   blending in the prior by t = 1 / (k + 1). */
OC_API bool ocGuideUpdate(OCGuide guide, uint32_t pass) OC_NOEXCEPT;
/* Forgets what was learned. */
OC_API bool ocGuideReset(OCGuide guide) OC_NOEXCEPT;
/* Adds, stopping at 2^64 - 1, a device's credits, already in fixed point
   (oc::guide::quantize), one per cell: fixed holds n unsigned 64-bit integers, uint64_t or
   the unsigned long long of CUDA's atomics, read as bytes; n is OCGuideData.n_feedback
   (else OC_ERROR_INVALID_ARGUMENT), and the guide Pairs (else OC_ERROR_INVALID_OPERATION); a
   refusal adds nothing. Any thread, as credits. A host's own table should stop at 2^64 - 1
   the same way: an add that wraps stores 2^64 - 1 after it. */
OC_API bool ocGuideAddFeedback(OCGuide guide, OCChannel channel, const void* fixed,
                               uint32_t n) OC_NOEXCEPT;
OC_API bool ocGuideGetData(OCGuide guide, OCGuideData* data) OC_NOEXCEPT;
/* The learned state, to load into a guide built from the same desc (a load checks its
   kind, emitter count and cells, and each pair's light, caster and infinite flag; Power:
   each emitter's): returns the bytes it needs, writing them if size allows; 0 on error.
   Both run between passes, as builds do: no credits may land meanwhile. A refused load
   changes nothing. */
OC_API size_t ocGuideStore(OCGuide guide, void* buffer, size_t size) OC_NOEXCEPT;
OC_API bool ocGuideLoad(OCGuide guide, const void* buffer, size_t size) OC_NOEXCEPT;
/* The table's density per cell, every pair's tile stacked (CK20 Fig. 8): width
   tile_res, height n_pairs x tile_res. With out null, only the size. */
OC_API bool ocGuideDebugImage(OCGuide guide, float* out, uint32_t* width,
                              uint32_t* height) OC_NOEXCEPT;

/* ------------------------------------------------------------------- beams */

typedef struct OCBeamMapDesc {
    uint32_t size;
    /* An RTCDevice whose memory monitor accounts for ours; null: the library's own. Embree
       runs on the most threads any of its devices asks for, and ours asks for all: a host
       that caps threads with "threads=N" passes its device, or the cap lapses while the map
       lives. The BVH build runs on Embree's tasking, not on OCDeviceDesc.dispatch: within
       the default TBB backend's arena it keeps OCDeviceDesc.threads, and otherwise only a
       host device's "threads=N" confines it. */
    void* rtc_device;
    uint32_t np;              /* the time kernel's neighbours, 1 to (INT_MAX - 3) / 6 (16) */
    uint32_t rtc_scene_flags; /* RTCSceneFlags for the BVH, e.g. RTC_SCENE_FLAG_COMPACT; 0 */
    /* RTC_BUILD_QUALITY_LOW, MEDIUM or HIGH (0 to 2); HIGH, mr-sanders' */
    uint32_t rtc_build_quality;
} OCBeamMapDesc;

static inline void ocBeamMapDescInit(OCBeamMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->np = 16;
    d->rtc_build_quality = 2;
}

typedef struct OCBeamMapImpl* OCBeamMap;

typedef struct OCBeamMapData {
    const OCBeamHeader* headers;
    const void* records;
    const OCPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    /* 0 at first; every ocBeamMapBuild, refused or failed too, and ocBeamMapClear takes a
       larger one that no other map or guide has had, until their shared count wraps at 2^32 */
    uint32_t generation;
} OCBeamMapData;

/* oc::beam::Query: a finite origin and dir, and t_near and t_far >= 0 (t_far may be +inf),
   as an Embree ray's. */
typedef struct OCBeamQuery {
    float origin[3];
    float dir[3];
    float t_near;
    float t_far;
    float u_width;
    float w_pixel;
    float time;
} OCBeamQuery;

/* oc::beam::Hit */
typedef struct OCBeamHit {
    float dir[3];
    float s;
    float tc;
    float d_cam;
    float k;
    float sin_theta;
} OCBeamHit;

/* Called for every beam the query's window meets whose time kernel, time_weight, is > 0:
   a timed beam whose weight is 0 is not visited, as mr-sanders. It must not throw: if it
   does, the gather visits no more and returns false with the error set. */
typedef void (*OCBeamVisitFunction)(void* user, uint32_t index, const OCBeamHit* hit,
                                    float time_weight);

/* Unsupported without beams (ocDeviceSupports "beams"). */
OC_API OCBeamMap ocNewBeamMap(OCDevice device, const OCBeamMapDesc* desc) OC_NOEXCEPT;
OC_API void ocRetainBeamMap(OCBeamMap map) OC_NOEXCEPT;
OC_API void ocReleaseBeamMap(OCBeamMap map) OC_NOEXCEPT;
/* Builds over a beam pass's deposits, taking them; a timed pass's widths come from the
   beams of other photons within max_radius (> 0). Refusals and failures as
   ocPhotonMapBuild's: every call first empties the map; a null pass, another device's or
   a photon pass, or max_radius <= 0 leaves the pass unchanged, and a refused beam
   (OCBeamHeader) fails the build after the deposits are taken. */
OC_API bool ocBeamMapBuild(OCBeamMap map, OCPass pass, float max_radius) OC_NOEXCEPT;
/* As ocPhotonMapClear; the BVH is freed too. */
OC_API void ocBeamMapClear(OCBeamMap map) OC_NOEXCEPT;
/* Valid until the next build or clear. */
OC_API bool ocBeamMapGetData(OCBeamMap map, OCBeamMapData* data) OC_NOEXCEPT;
/* Any thread during rendering. */
OC_API bool ocBeamMapGather(OCBeamMap map, const OCBeamQuery* query, OCBeamVisitFunction visit,
                            void* user) OC_NOEXCEPT;

OC_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif
