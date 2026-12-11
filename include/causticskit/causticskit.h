/* CausticsKit runtime: the C ABI (C99). Builds, learning, memory, errors and
   threads; lookups, warps and MIS are the core's C++ headers (core.h). Every object
   keeps its device alive and reports errors on it.

   Threads: appends, credits and lookups may come from any thread during rendering;
   builds, clears, updates, resets, stores and loads run between passes. The runtime's
   tasks run with flush-to-zero and denormals-are-zero, so builds do not depend on who
   schedules them; lookups (the core's, cskPhotonMapGather, cskBeamMapGather) run in the
   calling thread's floating-point mode, so a host that wants mr-sanders' bits renders
   with FTZ/DAZ set, as it does. */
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
    CSK_ERROR_INVALID_OPERATION,
    CSK_ERROR_OUT_OF_MEMORY,    /* the budget, the memory callback or the allocator refused */
    CSK_ERROR_CAPACITY,         /* a pass or a GPU photon store outgrew its capacity and failed
                                  as a whole, a GPU map was given more deposits or beams than
                                  OptiX's GAS holds or, in kd order, than INT_MAX, or a GPU beam
                                  store's wave outgrew its slots, which grew: append it anew
                                  (cskGpuBeamsCompact) */
    CSK_ERROR_UNSUPPORTED,      /* not in this build, or a combination v1 refuses */
    CSK_ERROR_VERSION_MISMATCH, /* the host was compiled against another view layout or OptiX ABI */
    CSK_ERROR_DEVICE /* a CUDA or OptiX call failed, or a CUDA error not the library's was pending
                       (causticskit_gpu.h); the message names the call and its result */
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

typedef struct CSKDeviceImpl* CSKDevice;

/* OIDN's maxMemoryMB -1: the library picks the budget. On the CPU that is the physical RAM,
   or 1 GiB where it cannot be read; it sets nothing aside for the host, so a host that wants
   passes split before the machine runs short sets a budget. A GPU device takes its CUDA
   device's free memory (cudaMemGetInfo) less a reserve of 256 MiB, plus what it holds, so that
   its room is the free memory less 256 MiB; it refuses with CSK_ERROR_OUT_OF_MEMORY where no
   more than 256 MiB is free (the reserve unsourced). */
#define CSK_MEMORY_BUDGET_AUTO INT64_C(-1)

typedef struct CSKDeviceDesc {
    uint32_t size;         /* sizeof(CSKDeviceDesc), so fields can be appended */
    uint32_t view_version; /* CSK_VIEW_VERSION */
    uint32_t threads;      /* the default backend's worker cap, at most INT_MAX; 0: all */
    /* The bytes the device may hold ("memory.bytes"): CSK_MEMORY_BUDGET_AUTO (the default),
       0 for unlimited, or a limit; below -1, cskNewDevice fails with CSK_ERROR_INVALID_ARGUMENT. */
    int64_t memory_budget;
    CSKErrorFunction error;
    void* error_user;
    CSKMemoryFunction memory;
    void* memory_user;
    /* Null: the default backend. A beam map's BVH build runs on Embree's own tasking
       either way (TBB workers for a TBB Embree), confined only by the default TBB
       backend's arena; a dispatcher host that needs it confined passes an rtc_device
       created with "threads=N" (CSKBeamMapDesc). */
    CSKDispatchFunction dispatch;
    void* dispatch_user;
} CSKDeviceDesc;

static inline void cskDeviceDescInit(CSKDeviceDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->view_version = CSK_VIEW_VERSION;
    d->memory_budget = CSK_MEMORY_BUDGET_AUTO;
}

CSK_API uint32_t cskGetVersion(void) CSK_NOEXCEPT; /* CSK_VERSION of the library */
CSK_API const char* cskGetVersionString(void) CSK_NOEXCEPT;

/* Null on failure, with the error passed to desc->error if there is one and kept for
   cskGetDeviceError(NULL). */
CSK_API CSKDevice cskNewDevice(const CSKDeviceDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainDevice(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskReleaseDevice(CSKDevice device) CSK_NOEXCEPT;

/* The calling thread's first error on the device since its last call, and the message,
   valid until the thread's next call on the device or the device's destruction; clears
   it. With a null device, the thread's last failed cskNewDevice or cskNewGpuDevice (Embree's
   and OIDN's model), its message valid until the thread's next cskGetDeviceError(NULL). Out of
   memory, an error may have reached only desc->error. */
CSK_API CSKError cskGetDeviceError(CSKDevice device, const char** message) CSK_NOEXCEPT;

/* Whether this build has a feature: "beams", "gpu", "tbb". */
CSK_API bool cskDeviceSupports(CSKDevice device, const char* feature) CSK_NOEXCEPT;

/* The budget as CSKDeviceDesc.memory_budget takes it (CSK_MEMORY_BUDGET_AUTO reads the RAM, or
   a GPU device's free memory, again), from any thread at any time, as OIIO's max_memory_MB:
   it applies to later reservations. Bytes already held stay held; above the budget, every
   reservation is refused until releases bring them under. False with
   CSK_ERROR_INVALID_ARGUMENT below -1; on a GPU device, AUTO fails as causticskit_gpu.h's
   calls do, the budget left as it was. */
CSK_API bool cskDeviceSetMemoryBudget(CSKDevice device, int64_t bytes) CSK_NOEXCEPT;

/* A counter or timing by name (OSL's stat: attributes): "memory.bytes", the bytes held
   against the budget now, and "memory.budget", the budget in bytes (0: unlimited); summed
   over the device's life, "device.dispatches" (parallel loops run on the dispatcher or the
   default backend), "pass.failed" (passes that failed), and of the builds that succeeded,
   "photon_map.deposits", "beam_map.beams", "beam_map.pieces" (cskBeamMapBuild's),
   "beam_map.build_seconds", "guide.build_seconds" and "photon_map.build_seconds", the sum of its
   phases' "photon_map.<phase>_seconds": take (the pass's segments indexed, or copied where its run
   table would not fit), copy (deposits into nodes, with a Global or PerQuery radius), top
   (the parallel split levels), bottom (the subtrees below them, with their records and
   times in node order and, but for Knn, their reach), payload (the top levels' records and
   times), radius (Knn's) and reach (the rest of it). False for another name. */
CSK_API bool cskDeviceGetStat(CSKDevice device, const char* name, double* value) CSK_NOEXCEPT;

/* ------------------------------------------------------------------ passes */

/* A deposit as the library stores it (csk::PhotonNode): the host sets pos, host_bits
   and radius, the Deposited policy's and the deposit's clip where its store serves as
   queries (csk::gpu::Queries), else 0; the build sets the rest. */
typedef struct CSKPhotonHeader {
    float pos[3];
    float radius;
    float csk_reserved;
    uint16_t csk_reserved2;
    uint16_t host_bits;
} CSKPhotonHeader;

/* A beam segment and its kernel's width (csk::beam::Header): the host sets p0, p1, radius,
   host_bits and cone_slope; the build sets csk_reserved. Radius and cone_slope are >= 0, and
   the box of the kernel's widest width under the map's pixel footprint (csk::beam::bounds, the
   larger of csk::beam::width at p0 and at p1) within +-1.844e18, Embree's range; a beam map
   refuses others. */
typedef struct CSKBeamHeader {
    float p0[3];
    float p1[3];
    float radius; /* the kernel's width at p0 */
    uint16_t csk_reserved;
    uint16_t host_bits;
    float cone_slope; /* its growth a unit of length along the beam (csk::beam::Header) */
} CSKBeamHeader;

/* csk::beam::PixelFootprint: where a camera sees them, no beam is narrower than angle times
   its distance from eye; angle 0 for none. */
typedef struct CSKPixelFootprint {
    float eye[3];
    float angle;
} CSKPixelFootprint;

/* A timed deposit's path time and kernel half width, fractions of the shutter
   (csk::PhotonTime). The host leaves h below 1 where the path met something that moves,
   and the build sets it; h = 1 is the whole shutter. */
typedef struct CSKPhotonTime {
    float t;
    float h;
} CSKPhotonTime;

typedef enum CSKPassKind { CSK_PASS_PHOTONS = 0, CSK_PASS_BEAMS } CSKPassKind;

typedef struct CSKPassDesc {
    uint32_t size;
    CSKPassKind kind;
    /* The host's payload per deposit; 0 for none. Built maps keep the records in arrays
       aligned as malloc's, for any fundamental type (alignof(max_align_t): 16 on x86-64
       Linux, 8 with MSVC or on Apple arm64), which is all a record may need. */
    uint32_t record_bytes;
    bool timed; /* every deposit has a CSKPhotonTime */
    /* Deposits (beams: segments), or 0 to derive it once, at cskNewPass, so that the pass and
       its photon build fit in the budget's headroom then (budget - "memory.bytes"): the
       headroom over 3 x (header + record_bytes + 8 if timed) bytes, a deposit's peak: the
       pass holds under twice its bytes (16 B an append), and its build adds the map. At most
       2^32 - 1, the most a build takes. A photon build's later steps peak lower, Knn's
       scratch included up to knn 500 (PLAN.md 7). Not set aside: memory the device takes
       after cskNewPass, Knn's scratch past knn 500, and a beam map's BVH and time widths. The
       BVH's bytes depend on the beams, so a beam pass filled to its derived capacity can
       fail its build (CSK_ERROR_OUT_OF_MEMORY) at any record size, csk::RgbBeam's included
       (PLAN.md 7). Unlimited under an unlimited budget. */
    int64_t capacity;
} CSKPassDesc;

static inline void cskPassDescInit(CSKPassDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
}

typedef struct CSKPassImpl* CSKPass;

CSK_API CSKPass cskNewPass(CSKDevice device, const CSKPassDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainPass(CSKPass pass) CSK_NOEXCEPT;
CSK_API void cskReleasePass(CSKPass pass) CSK_NOEXCEPT;

/* Appends n deposits to block `block`: n headers (CSKPhotonHeader or CSKBeamHeader), n
   records of record_bytes, and n times for a timed pass. Any thread, one at a time per
   block; a build takes the blocks in increasing index order, so the result does not
   depend on threads. Deposits with a non-finite position (a beam: either end) or, in a
   timed pass, a non-finite t or h are dropped. Past the capacity or the memory budget
   the pass fails as a whole (PLAN.md 7): false, the error set unless
   cskPhotonMapRunPasses will retry, and every later append does nothing but return
   false. A build takes the deposits, failed or not, unless it refuses its arguments
   (see cskPhotonMapBuild). */
CSK_API bool cskPassAppend(CSKPass pass, uint32_t block, const void* headers, const void* records,
                           const CSKPhotonTime* times, uint32_t n) CSK_NOEXCEPT;
/* The deposits the pass holds: neither dropped nor in a failing append, nor in any append
   after it fails. For PLAN.md 7's retry after CSK_ERROR_CAPACITY, n x capacity / needed, the
   host counts the deposits it offered (needed) and takes min(cskPassCapacity, 2^32 - 1) as
   the capacity. After CSK_ERROR_OUT_OF_MEMORY that factor does not shrink the pass to fit,
   and the host doesn't count the pass. */
CSK_API int64_t cskPassCount(CSKPass pass) CSK_NOEXCEPT;
CSK_API bool cskPassFailed(CSKPass pass) CSK_NOEXCEPT;
/* CSKPassDesc.capacity, or the one derived at cskNewPass (0: no headroom then), which a later
   budget change leaves as it is; INT64_MAX if unlimited. A build takes at most 2^32 - 1
   deposits and fails with CSK_ERROR_CAPACITY past them, whatever the capacity. */
CSK_API int64_t cskPassCapacity(CSKPass pass) CSK_NOEXCEPT;

/* ------------------------------------------------------------- photon maps */

/* Knn: a deposit with fewer than knn others within max_radius gets max_radius, infinite at its
   default (FLT_MAX, unsourced): hosts pass one [Jen01c 2.3.4], e.g. the scene's radius.
   Deposited: a radius of 0 is never found; NaN or negative fails the build with
   CSK_ERROR_INVALID_ARGUMENT. An infinite radius (Knn's default, or a deposited +inf) is
   found by every query with r > 0, its kernel radius r (csk::kernel_radius); a query
   without a radius gives it weight 0, so neither gather nor pick finds it. */
typedef enum CSKRadiusPolicy {
    CSK_RADIUS_KNN = 0,   /* distance to the knn-th nearest deposit, at most max_radius */
    CSK_RADIUS_GLOBAL,    /* csk::radius::global(r0, alpha, pass, dims) for every deposit */
    CSK_RADIUS_PER_QUERY, /* none: each query's radius, which must be > 0 (CPU) */
    CSK_RADIUS_DEPOSITED  /* the radius the host wrote at the deposit */
} CSKRadiusPolicy;

typedef struct CSKRadiusDesc {
    uint32_t size;
    CSKRadiusPolicy policy;
    uint32_t knn;     /* Knn: Np (16) */
    float max_radius; /* Knn: the cap, e.g. the scene's radius; also the time search's */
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

typedef struct CSKPhotonMapImpl* CSKPhotonMap;

typedef struct CSKPhotonMapData {
    const CSKPhotonHeader* nodes; /* kd order */
    const void* records;          /* the host's, in the same order */
    const CSKPhotonTime* times;   /* a timed pass's, else null */
    uint32_t count;
    uint32_t record_bytes;
    /* 0 at first; every cskPhotonMapBuild, refused or failed too, and cskPhotonMapClear takes a
       larger one that no other map or guide has had, until their shared count wraps at 2^32 */
    uint32_t generation;
} CSKPhotonMapData;

CSK_API CSKPhotonMap cskNewPhotonMap(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskRetainPhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;
CSK_API void cskReleasePhotonMap(CSKPhotonMap map) CSK_NOEXCEPT;

/* Builds over a photon pass's deposits, taking them: the pass is left empty for reuse.
   Every call first empties the map, so a refused or failed build leaves it empty and
   returns false with the error set. Refused arguments leave the pass unchanged: a null
   pass, another device's or a beam pass, an invalid desc, and timed deposits with any
   policy but Knn (v1 defines no other; CSK_ERROR_UNSUPPORTED). A failed pass, a refused
   deposit (CSKRadiusPolicy) or a refused allocation fails the build after the deposits
   are taken. A standalone host retries a build that failed with CSK_ERROR_CAPACITY or
   CSK_ERROR_OUT_OF_MEMORY over half the photons where PLAN.md 7's n x capacity / needed
   does not apply (cskPassCount): after CSK_ERROR_OUT_OF_MEMORY, or without a count of the
   deposits offered. Halving needs neither; cskPhotonMapRunPasses does it. */
CSK_API bool cskPhotonMapBuild(CSKPhotonMap map, CSKPass pass,
                               const CSKRadiusDesc* radius) CSK_NOEXCEPT;

/* cskPhotonMapBuild with the Knn policy's radii found on a GPU device (cskNewGpuDevice), which
   holds 28 B a deposit meanwhile, as the map's device holds 4 B, and waits for its stream as
   an upload does. From the first one, the CUDA context also keeps the kernel's stack, outside
   the budget: 1584 B a thread the GPU can run, 68 MiB more than before on an RTX 3090. The
   map is cskPhotonMapBuild's bit for bit, but where a squared coordinate difference is
   subnormal: the CPU's build flushes it to zero (above) and the GPU keeps it. Where the GPU
   does not take the radii (more than 64 neighbours) or fails at them (its memory refused, a
   CUDA error pending or its own: a warning on the map's device), under every other policy
   and with a null `gpu`, the CPU finds them. A `gpu` that is not a GPU device is refused. */
CSK_API bool cskPhotonMapBuildWith(CSKPhotonMap map, CSKPass pass, const CSKRadiusDesc* radius,
                                   CSKDevice gpu) CSK_NOEXCEPT;

/* The host's work on photons [first, last) of a run. */
typedef void (*CSKPhotonRangeFunction)(void* user, uint64_t first, uint64_t last);

/* Photons [0, count) in as many builds as the pass's capacity and the memory budget allow
   (PLAN.md 7), each over a range [first, last) of them, in order: trace(user, first, last)
   deposits the range's photons in the pass, from any threads, the map is built over them,
   and use(user, first, last) reads it, e.g. adds its gathers to the host's sums; the next
   range empties it first, and the last range's stays. A build that fails with
   CSK_ERROR_CAPACITY or CSK_ERROR_OUT_OF_MEMORY is retried over the first half of its
   range, traced again, while the range holds more than one photon; the pass keeps the
   smaller range for later runs. Only radii the stored set does not set are split so
   (PerQuery, Global, Deposited): a Knn radius grows as fewer photons are stored, so a Knn
   run, timed ones included, is one build over [0, count) that fails as a whole. A
   refused argument leaves the pass unchanged and calls neither function; any other
   failure ends the run. Either returns false with the error set and the map empty. A
   failure the run retries is no thread's error: it reaches CSKDeviceDesc.error once, as
   CSK_SEVERITY_WARNING, and the append that met it returns false without an error. The
   functions run on the calling thread and must not throw: if one does, the run ends as a
   failure. */
CSK_API bool cskPhotonMapRunPasses(CSKPhotonMap map, CSKPass pass, const CSKRadiusDesc* radius,
                                   uint64_t count, CSKPhotonRangeFunction trace,
                                   CSKPhotonRangeFunction use, void* user) CSK_NOEXCEPT;

/* Empties the map and frees its arrays, at a new generation: what every build does first,
   with no pass or radius. A null map is ignored. */
CSK_API void cskPhotonMapClear(CSKPhotonMap map) CSK_NOEXCEPT;

/* What the core's PhotonMapView reads, valid until the next build or clear; its box comes
   from cskPhotonMapGetBounds. */
CSK_API bool cskPhotonMapGetData(CSKPhotonMap map, CSKPhotonMapData* data) CSK_NOEXCEPT;
/* The box of the deposits' positions, PhotonMapView's lo and hi, where a lookup starts;
   lo > hi for an empty map. */
CSK_API bool cskPhotonMapGetBounds(CSKPhotonMap map, float lo[3], float hi[3]) CSK_NOEXCEPT;

typedef enum CSKKernel { CSK_KERNEL_CONE = 0, CSK_KERNEL_UNIFORM } CSKKernel;

/* csk::Query */
typedef struct CSKQuery {
    float x[3];
    float u;
    float r;
    float time;
} CSKQuery;

typedef void (*CSKGatherFunction)(void* user, uint32_t index, float weight);

/* csk::gather, not inlined: for bindings and tests. */
CSK_API bool cskPhotonMapGather(CSKPhotonMap map, const CSKQuery* query, CSKKernel kernel,
                                CSKGatherFunction visit, void* user) CSK_NOEXCEPT;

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
   is Power's. */
typedef struct CSKCaster {
    uint32_t id; /* the host's id, which a Pairs photon's first hit must be; 0xFFFFFFFF: any, for
                    the only caster, as an infinite radius is */
    float center[3];
    float radius; /* >= 0, or INFINITY for the only caster */
} CSKCaster;

typedef struct CSKGuideDesc {
    uint32_t size;
    CSKGuideKind kind;
    const CSKEmitter* emitters;
    uint32_t n_emitters;
    const CSKCaster* casters; /* Pairs */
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
   the next build, update, reset, load or upload. */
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
       (csk::guide::credit, cskGuideAddFeedback), so a sum does not depend on its order;
       mr-sanders' wrap at 2^64 (PLAN.md 6) */
    uint64_t* feedback_surface;
    uint64_t* feedback_beam;
    uint32_t n_feedback;
    /* 0 at first; every build, update and reset, and a load that succeeds, takes a larger
       one that no other guide or map has had, until their shared count wraps at 2^32. On a GPU
       device an emission upload takes from's; a guide without an emission (a failed build,
       update, reset or emission upload) has 0. */
    uint32_t generation;
} CSKGuideData;

typedef enum CSKChannel { CSK_CHANNEL_SURFACE = 0, CSK_CHANNEL_BEAM } CSKChannel;

typedef struct CSKGuideImpl* CSKGuide;

CSK_API CSKGuide cskNewGuide(CSKDevice device) CSK_NOEXCEPT;
CSK_API void cskRetainGuide(CSKGuide guide) CSK_NOEXCEPT;
CSK_API void cskReleaseGuide(CSKGuide guide) CSK_NOEXCEPT;

/* Every call first empties the guide, so a refused or failed build leaves it empty and
   returns false with the error set. Pairs whose cells would exceed the memory budget are
   refused, and the host falls back to Power (PLAN.md 7). desc's arrays are host memory. On a GPU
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
/* Adds, stopping at 2^64 - 1, a device's credits, already in fixed point
   (csk::guide::quantize), one per cell: fixed holds n unsigned 64-bit integers, uint64_t or
   the unsigned long long of CUDA's atomics, read as bytes; n is CSKGuideData.n_feedback
   (else CSK_ERROR_INVALID_ARGUMENT), and the guide Pairs (else CSK_ERROR_INVALID_OPERATION); a
   refusal adds nothing. Any thread, as credits. A host's own table should stop at 2^64 - 1
   the same way: an add that wraps stores 2^64 - 1 after it. */
CSK_API bool cskGuideAddFeedback(CSKGuide guide, CSKChannel channel, const void* fixed,
                                 uint32_t n) CSK_NOEXCEPT;
CSK_API bool cskGuideGetData(CSKGuide guide, CSKGuideData* data) CSK_NOEXCEPT;
/* The learned state, to load into a guide built from the same desc (a load checks its
   kind, emitter count and cells, and each pair's light, caster and infinite flag; Power:
   each emitter's): returns the bytes it needs, writing them if size allows; 0 on error.
   Both run between passes, as builds do: no credits may land meanwhile. A refused load
   changes nothing. */
CSK_API size_t cskGuideStore(CSKGuide guide, void* buffer, size_t size) CSK_NOEXCEPT;
CSK_API bool cskGuideLoad(CSKGuide guide, const void* buffer, size_t size) CSK_NOEXCEPT;
/* The table's density per cell, every pair's tile stacked (CK20 Fig. 8): width
   tile_res, height n_pairs x tile_res. With out null, only the size. */
CSK_API bool cskGuideDebugImage(CSKGuide guide, float* out, uint32_t* width,
                                uint32_t* height) CSK_NOEXCEPT;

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
   parent, if any, accounts for; after a build, reset or load of from that keeps the count,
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

/* ------------------------------------------------------------------- beams */

typedef struct CSKBeamMapDesc {
    uint32_t size;
    /* An RTCDevice whose memory monitor accounts for ours; null: the library's own. Embree
       runs on the most threads any of its devices asks for, and ours asks for all: a host
       that caps threads with "threads=N" passes its device, or the cap lapses while the map
       lives. The BVH build runs on Embree's tasking, not on CSKDeviceDesc.dispatch: within
       the default TBB backend's arena it keeps CSKDeviceDesc.threads, and otherwise only a
       host device's "threads=N" confines it. A runtime that links no oneTBB (README.md,
       CAUSTICSKIT_TASKING) cannot hand a TBB Embree's workers its FTZ and DAZ, which Embree
       asks for on every thread (its README, MXCSR): without them its SAH build measured
       several times slower on 20 threads (PLAN.md 24). */
    void* rtc_device;
    uint32_t np; /* the time kernel's neighbours, 1 to (INT_MAX - 3) / 6 (16) */
    /* RTCSceneFlags for a timed build's scene, which finds the time neighbours and is
       released with the build; 0 */
    uint32_t rtc_scene_flags;
    /* RTC_BUILD_QUALITY_LOW, MEDIUM or HIGH (0 to 2) for that scene and for the BVH, which
       rtcBuildBVH builds at HIGH as at MEDIUM. LOW's BVH builds sooner and keeps about half
       as many bytes again (PLAN.md 7); HIGH, Embree's for final-frame rendering */
    uint32_t rtc_build_quality;
    CSKPixelFootprint pixel_footprint; /* the beams' (csk::beam::width): none */
} CSKBeamMapDesc;

static inline void cskBeamMapDescInit(CSKBeamMapDesc* d) {
    memset(d, 0, sizeof(*d));
    d->size = sizeof(*d);
    d->np = 16;
    d->rtc_build_quality = 2;
}

typedef struct CSKBeamMapImpl* CSKBeamMap;

typedef struct CSKBeamMapData {
    const CSKBeamHeader* headers;
    const void* records;
    const CSKPhotonTime* times;
    uint32_t count;
    uint32_t record_bytes;
    /* 0 at first; every cskBeamMapBuild, refused or failed too, and cskBeamMapClear takes a
       larger one that no other map or guide has had, until their shared count wraps at 2^32 */
    uint32_t generation;
    CSKPixelFootprint pixel_footprint; /* the desc's */
} CSKBeamMapData;

/* csk::beam::Query: a ray Embree takes, its origin and dir within +-1.844e18 and t_near and
   t_far >= 0 (t_far may be +inf); cskBeamMapGather refuses others. */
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

/* Called for every beam the query's window meets whose time kernel, time_weight, is > 0:
   a timed beam whose weight is 0, which adds nothing, is not visited. It must not throw: if it
   does, the gather visits no more and returns false with the error set. */
typedef void (*CSKBeamVisitFunction)(void* user, uint32_t index, const CSKBeamHit* hit,
                                     float time_weight);

/* Unsupported without beams (cskDeviceSupports "beams"). */
CSK_API CSKBeamMap cskNewBeamMap(CSKDevice device, const CSKBeamMapDesc* desc) CSK_NOEXCEPT;
CSK_API void cskRetainBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
CSK_API void cskReleaseBeamMap(CSKBeamMap map) CSK_NOEXCEPT;
/* Builds over a beam pass's deposits, taking them; a timed pass's widths come from the
   beams of other photons within max_radius (> 0). The BVH is over the beams cut under the
   desc's pixel footprint into pieces 16 widths long, a beam's last taking the rest of it, so it
   grows with the beams' lengths over their widths; a beam of width 0 at p0 is one piece. Refusals
   and failures as cskPhotonMapBuild's: every call first empties the map; a null pass, another
   device's or a photon pass, or max_radius <= 0 leaves the pass unchanged, and a refused beam
   (CSKBeamHeader) fails the build after the deposits are taken. */
CSK_API bool cskBeamMapBuild(CSKBeamMap map, CSKPass pass, float max_radius) CSK_NOEXCEPT;
/* As cskPhotonMapClear; the BVH is freed too. */
CSK_API void cskBeamMapClear(CSKBeamMap map) CSK_NOEXCEPT;
/* Valid until the next build or clear. */
CSK_API bool cskBeamMapGetData(CSKBeamMap map, CSKBeamMapData* data) CSK_NOEXCEPT;
/* Any thread during rendering. */
CSK_API bool cskBeamMapGather(CSKBeamMap map, const CSKBeamQuery* query, CSKBeamVisitFunction visit,
                              void* user) CSK_NOEXCEPT;

CSK_API_NAMESPACE_END
#if defined(__cplusplus) && !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif
