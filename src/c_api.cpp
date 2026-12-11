// The C ABI's entry points: validate, call the device, and turn exceptions into errors.
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "cull_mask.h"
#include "device.h"
#include "guiding.h"
#include "knn.h"
#include "object.h"
#include "pass.h"
#include "photon_map.h"
#if CSK_ENABLE_BEAMS
#include "beam_map.h"
#endif
#include <causticskit/causticskit_gpu.h>
#if CSK_ENABLE_GPU
#include "gpu/beams.h"
#include "gpu/cull_mask.h"
#include "gpu/deposits.h"
#include "gpu/guide.h"
#include "gpu/pairs.h"
#include "gpu/photon_map.h"
#include "run_passes.h"
#if CSK_ENABLE_BEAMS
#include "gpu/beam_map.h"
#endif
#endif

CSK_API_NAMESPACE_BEGIN

namespace {

// Runs f, recording what it throws on `d` (if any) for the calling thread and returning
// `fallback`.
template <class R, class F> R guarded(CSKDeviceImpl* d, R fallback, F&& f) noexcept {
    try {
        return f();
    } catch (csk::detail::Failure const& e) {
        if (d)
            d->record(e.code, e.what(), e.severity);
    } catch (std::bad_alloc const&) {
        if (d)
            d->record(CSK_ERROR_OUT_OF_MEMORY, "out of memory");
    } catch (std::exception const& e) {
        if (d)
            d->record(CSK_ERROR_UNKNOWN, e.what());
    } catch (...) {
        if (d)
            d->record(CSK_ERROR_UNKNOWN, "unknown exception");
    }
    return fallback;
}

void check(bool ok, char const* message) {
    if (!ok)
        throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT, message);
}

template <class T> void check_desc(T const* desc, char const* message) {
    check(desc && desc->size >= sizeof(T), message);
}

// Objects given to one call must share a device.
void check_device(csk::detail::Object const* a, csk::detail::Object const* b) {
    check(a->device == b->device, "the objects belong to different devices");
}

// The CPU's objects belong to CPU devices (critic G18).
void check_cpu(CSKDevice d, char const* message) {
    check(!d->gpu, message);
}

#if CSK_ENABLE_GPU
// Device arrays of floats and words.
bool aligned(void const* a, uint32_t stride) {
    return reinterpret_cast<std::uintptr_t>(a) % 4 == 0 && stride % 4 == 0;
}

void check_queries(CSKGpuQueries const* q) {
    check_desc(q, "CSKGpuQueries: size < sizeof(CSKGpuQueries)");
    check(!q->count || q->x, "CSKGpuQueries: null positions");
    check(aligned(q->x, q->x_stride) && aligned(q->r, q->r_stride) &&
              aligned(q->time, q->time_stride),
          "CSKGpuQueries: a pointer or stride not a multiple of 4");
}
#endif

#if CSK_ENABLE_BEAMS
// A beam map's: a finite eye and angle >= 0.
void check_footprint(CSKPixelFootprint const& f, char const* desc) {
    if (!(std::isfinite(f.eye[0]) && std::isfinite(f.eye[1]) && std::isfinite(f.eye[2]) &&
          std::isfinite(f.angle) && f.angle >= 0.0f))
        throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                   std::string(desc) + ": pixel_footprint's eye not finite, or "
                                                       "its angle < 0 or not finite");
}
#endif

#if CSK_ENABLE_GPU
// A GPU map's device and desc (plan-m3 2.3; critic G15: OptiX's limits on the device).
void check_map(CSKDevice d, CSKGpuMapDesc const* desc, char const* message) {
    check(d->gpu != nullptr, message);
    check_desc(desc, "CSKGpuMapDesc: not initialized by cskGpuMapDescInit");
    check(desc->accel >= CSK_GPU_ACCEL_IAS && desc->accel <= CSK_GPU_ACCEL_NONE,
          "CSKGpuMapDesc: unknown accel");
    csk::detail::Gpu const& g = *d->gpu;
    check(desc->accel == CSK_GPU_ACCEL_NONE || g.desc.optix_context,
          "CSKGpuMapDesc: an acceleration structure on a device without an OptiX context");
    check(desc->accel != CSK_GPU_ACCEL_IAS ||
              (desc->sbt_offset <= g.max_sbt_offset &&
               (g.visibility_mask_bits >= 32 ||
                desc->visibility_mask >> g.visibility_mask_bits == 0)),
          "CSKGpuMapDesc: sbt_offset or visibility_mask past OptiX's limits");
    check(static_cast<uint32_t>(desc->build_quality) <= CSK_BUILD_QUALITY_HIGH,
          "CSKGpuMapDesc: build_quality not LOW, MEDIUM or HIGH");
}
#endif

template <class T> void retain(T* o) noexcept {
    if (o)
        o->refs.fetch_add(1, std::memory_order_relaxed);
}

void check_radius(CSKRadiusDesc const* r) {
    check_desc(r, "CSKRadiusDesc: not initialized by cskRadiusDescInit");
    check(r->policy >= CSK_RADIUS_KNN && r->policy <= CSK_RADIUS_DEPOSITED,
          "CSKRadiusDesc: unknown policy");
    check(r->knn >= 1 && r->max_radius > 0.0f, "CSKRadiusDesc: knn < 1 or max_radius <= 0");
    if (r->policy == CSK_RADIUS_GLOBAL)
        check(r->r0 > 0.0f && r->r0 < 3.40282347e38f && r->alpha > 0.0f && r->alpha <= 1.0f &&
                  (r->dims == 2 || r->dims == 3),
              "CSKRadiusDesc: Global needs 0 < r0 < inf, 0 < alpha <= 1, dims 2 or 3");
}

// A photon map build's arguments, after emptying the map.
void check_build(CSKPhotonMap m, CSKPass p, CSKRadiusDesc const* r) {
    m->clear();
    check(p != nullptr, "cskPhotonMapBuild: null pass");
    check_device(m, p);
    check(p->desc.kind == CSK_PASS_PHOTONS, "cskPhotonMapBuild: not a photon pass");
    check_radius(r);
}

// Whether a cull mask's cells, of edge 2 x radius, invert.
bool cull_radius(float radius) {
    return radius > 0.0f && radius < 3.40282347e38f && 0.5f / radius < 3.40282347e38f;
}

#if CSK_ENABLE_GPU
// A device build's arguments, after emptying the map: n deposits, timed or not (plan-m3 2.3).
void check_build(char const* what, CSKGpuPhotonMap m, uint32_t n, bool timed,
                 CSKRadiusDesc const* r) {
    check_radius(r);
    bool const accel = m->desc().accel != CSK_GPU_ACCEL_NONE;
    bool const knn = r->policy == CSK_RADIUS_KNN;
    auto const refuse = [&](bool refused, CSKError e, char const* why) {
        if (refused)
            throw csk::detail::Failure(e, std::string(what) + why);
    };
    // PLAN.md 3.3, as cskPhotonMapBuild
    refuse(timed && !knn, CSK_ERROR_UNSUPPORTED, ": timed deposits take the Knn policy only");
    static_assert(csk::detail::kKnnHeap == 65, "the message names 64");
    refuse(knn && r->knn >= csk::detail::kKnnHeap, CSK_ERROR_UNSUPPORTED,
           ": Knn radii of more than 64 neighbours need the CPU map");
    refuse(accel && n && r->policy == CSK_RADIUS_PER_QUERY, CSK_ERROR_UNSUPPORTED,
           ": a PerQuery map takes CSK_GPU_ACCEL_NONE"); // as cskGpuPhotonMapUpload
    refuse((!accel || knn) && n > static_cast<uint32_t>(INT_MAX), CSK_ERROR_CAPACITY,
           ": more deposits than the kd order's sort counts (INT_MAX)");
    csk::detail::GpuMap::check_capacity(*m->device->gpu, m->desc(), what, "deposits", n);
}
#endif

// The calling thread's last failed device creation, for cskGetDeviceError(NULL), and the one it
// returned; a GPU device's messages are made at the failure, so they are copied. Trivially
// destructible, as device.cpp's thread state.
struct CreationError {
    CSKError code = CSK_ERROR_NONE;
    char message[192] = "";
};
thread_local CreationError t_creation, t_taken;

CSKDevice creation_failed(CSKDeviceDesc const* desc, CSKError code, char const* message) {
    t_creation.code = code;
    std::snprintf(t_creation.message, sizeof(t_creation.message), "%s", message);
    if (desc && desc->error)
        desc->error(desc->error_user, code, CSK_SEVERITY_ERROR, message);
    return nullptr;
}

} // namespace

#if !defined(CAUSTICSKIT_API_NAMESPACE)
extern "C" {
#endif

CSK_API uint32_t cskGetVersion(void) CSK_NOEXCEPT {
    return CSK_VERSION;
}
CSK_API char const* cskGetVersionString(void) CSK_NOEXCEPT {
    return CSK_VERSION_STRING;
}

CSK_API CSKDevice cskNewDevice(CSKDeviceDesc const* desc) CSK_NOEXCEPT {
    if (!desc)
        return creation_failed(nullptr, CSK_ERROR_INVALID_ARGUMENT, "null CSKDeviceDesc");
    if (desc->size < sizeof(CSKDeviceDesc)) {
        // Only a desc this long can be trusted to hold the callback.
        bool const callback = desc->size >= offsetof(CSKDeviceDesc, memory);
        return creation_failed(callback ? desc : nullptr, CSK_ERROR_INVALID_ARGUMENT,
                               "CSKDeviceDesc: not initialized by cskDeviceDescInit");
    }
    if (desc->view_version != CSK_VIEW_VERSION)
        return creation_failed(desc, CSK_ERROR_VERSION_MISMATCH,
                               "the host was compiled against another CSK_VIEW_VERSION");
    if (desc->memory_budget < CSK_MEMORY_BUDGET_AUTO ||
        desc->threads > static_cast<uint32_t>(INT_MAX))
        return creation_failed(desc, CSK_ERROR_INVALID_ARGUMENT,
                               "CSKDeviceDesc: memory_budget < -1 or threads > INT_MAX");
    try {
        return new CSKDeviceImpl(*desc);
    } catch (...) {
        return creation_failed(desc, CSK_ERROR_OUT_OF_MEMORY, "device creation failed");
    }
}

CSK_API void cskRetainDevice(CSKDevice d) CSK_NOEXCEPT {
    if (d)
        d->refs.fetch_add(1, std::memory_order_relaxed);
}

CSK_API void cskReleaseDevice(CSKDevice d) CSK_NOEXCEPT {
    if (d)
        csk::detail::release(d);
}

CSK_API CSKError cskGetDeviceError(CSKDevice d, char const** message) CSK_NOEXCEPT {
    if (!d) {
        t_taken = std::exchange(t_creation, CreationError{});
        if (message)
            *message = t_taken.message;
        return t_taken.code;
    }
    return d->take_error(message);
}

CSK_API bool cskDeviceSupports(CSKDevice d, char const* feature) CSK_NOEXCEPT {
    if (!d || !feature)
        return false;
    if (std::strcmp(feature, "beams") == 0)
        return CSK_ENABLE_BEAMS != 0;
    if (std::strcmp(feature, "gpu") == 0)
        return CSK_ENABLE_GPU != 0;
    if (std::strcmp(feature, "tbb") == 0)
        return CSK_TASKING_TBB != 0;
    return false;
}

CSK_API bool cskDeviceSetMemoryBudget(CSKDevice d, int64_t bytes) CSK_NOEXCEPT {
    if (!d)
        return false;
    return guarded(d, false, [&] {
        check(bytes >= CSK_MEMORY_BUDGET_AUTO, "cskDeviceSetMemoryBudget: bytes < -1");
#if CSK_ENABLE_GPU
        // What the device holds is not free, and counts against the budget once.
        if (d->gpu && bytes == CSK_MEMORY_BUDGET_AUTO)
            bytes = csk::detail::automatic_gpu_budget(*d->gpu) + d->bytes();
#endif
        d->set_budget(bytes);
        return true;
    });
}

CSK_API bool cskDeviceGetStat(CSKDevice d, char const* name, double* value) CSK_NOEXCEPT {
    if (!d || !name || !value)
        return false;
    return guarded(d, false, [&] { return d->stat(name, *value); });
}

/* --------------------------------------------------------------------- gpu */

CSK_API CSKDevice cskNewGpuDevice(CSKDevice parent, CSKGpuDeviceDesc const* desc) CSK_NOEXCEPT {
    CSKDeviceDesc d;
    cskDeviceDescInit(&d);
    if (parent) {
        d.error = parent->desc.error;
        d.error_user = parent->desc.error_user;
    }
#if CSK_ENABLE_GPU
    if (!desc || desc->size < sizeof(CSKGpuDeviceDesc))
        return creation_failed(&d, CSK_ERROR_INVALID_ARGUMENT,
                               "CSKGpuDeviceDesc: not initialized by cskGpuDeviceDescInit");
    if (desc->error) {
        d.error = desc->error;
        d.error_user = desc->error_user;
    }
    if (desc->view_version != CSK_VIEW_VERSION)
        return creation_failed(&d, CSK_ERROR_VERSION_MISMATCH,
                               "the host was compiled against another CSK_VIEW_VERSION");
    if (parent && parent->gpu)
        return creation_failed(&d, CSK_ERROR_INVALID_ARGUMENT,
                               "cskNewGpuDevice: the parent is a GPU device");
    if (desc->memory_budget < CSK_MEMORY_BUDGET_AUTO || !desc->alloc != !desc->free)
        return creation_failed(&d, CSK_ERROR_INVALID_ARGUMENT,
                               "CSKGpuDeviceDesc: memory_budget < -1, or alloc without free or "
                               "the reverse");
    try {
        return csk::detail::new_gpu_device(parent, *desc, d);
    } catch (csk::detail::Failure const& e) {
        return creation_failed(&d, e.code, e.what());
    } catch (...) {
        return creation_failed(&d, CSK_ERROR_OUT_OF_MEMORY, "device creation failed");
    }
#else
    (void)desc;
    return creation_failed(&d, CSK_ERROR_UNSUPPORTED,
                           "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
#endif
}

#if CSK_ENABLE_GPU
CSK_API CSKGpuPhotonMap cskNewGpuPhotonMap(CSKDevice d, CSKGpuMapDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuPhotonMap{}, [&] {
        check_map(d, desc, "cskNewGpuPhotonMap: a CPU device");
        return new CSKGpuPhotonMapImpl(d, *desc);
    });
}

CSK_API void cskRetainGpuPhotonMap(CSKGpuPhotonMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseGpuPhotonMap(CSKGpuPhotonMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskGpuPhotonMapUpload(CSKGpuPhotonMap m, CSKPhotonMap cpu) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(cpu != nullptr, "cskGpuPhotonMapUpload: null map");
        m->upload(*cpu);
        return true;
    });
}

CSK_API bool cskGpuPhotonMapDownload(CSKGpuPhotonMap m, CSKPhotonMap cpu) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(cpu != nullptr, "cskGpuPhotonMapDownload: null map");
        m->download(*cpu);
        return true;
    });
}

CSK_API bool cskGpuPhotonMapCopyFrom(CSKGpuPhotonMap m, CSKGpuPhotonMap from) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(from != nullptr, "cskGpuPhotonMapCopyFrom: null map");
        m->copy_from(*from);
        return true;
    });
}

CSK_API void cskGpuPhotonMapClear(CSKGpuPhotonMap m) CSK_NOEXCEPT {
    if (m)
        m->clear();
}

CSK_API bool cskGpuPhotonMapGetData(CSKGpuPhotonMap m, CSKGpuPhotonMapData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}
#else
CSK_API CSKGpuPhotonMap cskNewGpuPhotonMap(CSKDevice d, CSKGpuMapDesc const*) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuPhotonMap(CSKGpuPhotonMap) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuPhotonMap(CSKGpuPhotonMap) CSK_NOEXCEPT {}
CSK_API bool cskGpuPhotonMapUpload(CSKGpuPhotonMap, CSKPhotonMap) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapDownload(CSKGpuPhotonMap, CSKPhotonMap) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapCopyFrom(CSKGpuPhotonMap, CSKGpuPhotonMap) CSK_NOEXCEPT {
    return false;
}
CSK_API void cskGpuPhotonMapClear(CSKGpuPhotonMap) CSK_NOEXCEPT {}
CSK_API bool cskGpuPhotonMapGetData(CSKGpuPhotonMap, CSKGpuPhotonMapData*) CSK_NOEXCEPT {
    return false;
}
#endif

#if CSK_ENABLE_GPU && CSK_ENABLE_BEAMS
CSK_API CSKGpuBeamMap cskNewGpuBeamMap(CSKDevice d, CSKGpuMapDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuBeamMap{}, [&] {
        check_map(d, desc, "cskNewGpuBeamMap: a CPU device");
        check(desc->np >= 1 && desc->np <= (INT_MAX - 3) / 6,
              "CSKGpuMapDesc: np < 1 or > (INT_MAX - 3) / 6");
        check_footprint(desc->pixel_footprint, "CSKGpuMapDesc");
        return new CSKGpuBeamMapImpl(d, *desc);
    });
}

CSK_API void cskRetainGpuBeamMap(CSKGpuBeamMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseGpuBeamMap(CSKGpuBeamMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskGpuBeamMapUpload(CSKGpuBeamMap m, CSKBeamMap cpu) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(cpu != nullptr, "cskGpuBeamMapUpload: null map");
        m->upload(cpu->data());
        return true;
    });
}

CSK_API void cskGpuBeamMapClear(CSKGpuBeamMap m) CSK_NOEXCEPT {
    if (m)
        m->clear();
}

CSK_API bool cskGpuBeamMapGetData(CSKGpuBeamMap m, CSKGpuBeamMapData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}

CSK_API bool cskGpuBeamMapBuild(CSKGpuBeamMap m, CSKGpuBeamArrays const* a,
                                float max_radius) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        m->clear();
        check_desc(a, "CSKGpuBeamArrays: size < sizeof(CSKGpuBeamArrays)");
        check(!a->count || (a->headers && (a->records || !a->record_bytes)),
              "cskGpuBeamMapBuild: null arrays");
        check(max_radius > 0.0f, "cskGpuBeamMapBuild: max_radius <= 0");
        m->build(*a, max_radius, "cskGpuBeamMapBuild");
        return true;
    });
}

CSK_API bool cskGpuBeamMapBuildBeams(CSKGpuBeamMap m, CSKGpuBeams b,
                                     float max_radius) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        m->clear();
        check(b != nullptr, "cskGpuBeamMapBuildBeams: null beams");
        check_device(m, b);
        check(max_radius > 0.0f, "cskGpuBeamMapBuildBeams: max_radius <= 0");
        m->build(b->arrays(), max_radius, "cskGpuBeamMapBuildBeams");
        b->empty();
        return true;
    });
}

CSK_API bool cskGpuBeamMapFindPairs(CSKGpuBeamMap m, CSKGpuBeamQueries const* q, CSKGpuPairs p,
                                    CSKPhotonRangeFunction use, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        check(p != nullptr, "cskGpuBeamMapFindPairs: null pairs");
        check_device(m, p);
        check_desc(q, "CSKGpuBeamQueries: size < sizeof(CSKGpuBeamQueries)");
        check(use != nullptr, "cskGpuBeamMapFindPairs: null function");
        check(!q->count || q->queries, "CSKGpuBeamQueries: null queries");
        check(aligned(q->queries, q->stride) && (!q->stride || q->stride >= sizeof(CSKBeamQuery)),
              "CSKGpuBeamQueries: a pointer or stride not a multiple of 4, or a stride below "
              "sizeof(CSKBeamQuery)");
        p->find(*m, *q, use, user);
        return true;
    });
}
#else
CSK_API CSKGpuBeamMap cskNewGpuBeamMap(CSKDevice d, CSKGpuMapDesc const*) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime or no beams "
                                         "(CAUSTICSKIT_ENABLE_GPU, CAUSTICSKIT_ENABLE_BEAMS)");
    return nullptr;
}
CSK_API void cskRetainGpuBeamMap(CSKGpuBeamMap) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuBeamMap(CSKGpuBeamMap) CSK_NOEXCEPT {}
CSK_API bool cskGpuBeamMapUpload(CSKGpuBeamMap, CSKBeamMap) CSK_NOEXCEPT {
    return false;
}
CSK_API void cskGpuBeamMapClear(CSKGpuBeamMap) CSK_NOEXCEPT {}
CSK_API bool cskGpuBeamMapGetData(CSKGpuBeamMap, CSKGpuBeamMapData*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamMapBuild(CSKGpuBeamMap, CSKGpuBeamArrays const*, float) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamMapBuildBeams(CSKGpuBeamMap, CSKGpuBeams, float) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamMapFindPairs(CSKGpuBeamMap, CSKGpuBeamQueries const*, CSKGpuPairs,
                                    CSKPhotonRangeFunction, void*) CSK_NOEXCEPT {
    return false;
}
#endif

/* -------------------------------------------------------------- gpu guides */

#if CSK_ENABLE_GPU
CSK_API CSKGpuGuide cskNewGpuGuide(CSKDevice d) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuGuide{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuGuide: not a GPU device");
        return new CSKGpuGuideImpl(d);
    });
}

CSK_API void cskRetainGpuGuide(CSKGpuGuide g) CSK_NOEXCEPT {
    retain(g);
}
CSK_API void cskReleaseGpuGuide(CSKGpuGuide g) CSK_NOEXCEPT {
    csk::detail::release_object(g);
}

CSK_API bool cskGpuGuideUpload(CSKGpuGuide g, CSKGuide cpu, uint32_t parts) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(cpu != nullptr, "cskGpuGuideUpload: null guide");
        check((parts &
               ~(CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK | CSK_GPU_GUIDE_VISIBILITY)) == 0,
              "cskGpuGuideUpload: unknown parts");
        g->upload(*cpu, parts);
        return true;
    });
}

CSK_API bool cskGpuGuideGetData(CSKGpuGuide g, CSKGuideData* data) CSK_NOEXCEPT {
    if (!g || !data)
        return false;
    *data = g->data();
    return true;
}

CSK_API bool cskGpuGuideCollect(CSKGpuGuide g, CSKGuide cpu, uint32_t channels) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(cpu != nullptr, "cskGpuGuideCollect: null guide");
        check((channels & ~(1u << CSK_CHANNEL_SURFACE | 1u << CSK_CHANNEL_BEAM)) == 0,
              "cskGpuGuideCollect: unknown channels");
        g->collect(*cpu, channels);
        return true;
    });
}

CSK_API bool cskGpuGuideDiscard(CSKGpuGuide g) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->discard();
        return true;
    });
}
CSK_API bool cskGpuGuideUpdate(CSKGpuGuide g, uint32_t pass) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(pass >= 1, "cskGpuGuideUpdate: pass < 1");
        g->update(pass);
        return true;
    });
}
CSK_API bool cskGpuGuideBuild(CSKGpuGuide g, CSKGuideDesc const* desc) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->clear();
        check_desc(desc, "CSKGuideDesc: not initialized by cskGuideDescInit");
        g->build(*desc);
        return true;
    });
}
CSK_API bool cskGpuGuideReset(CSKGpuGuide g) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->reset();
        return true;
    });
}
#else
CSK_API CSKGpuGuide cskNewGpuGuide(CSKDevice d) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuGuide(CSKGpuGuide) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuGuide(CSKGpuGuide) CSK_NOEXCEPT {}
CSK_API bool cskGpuGuideUpload(CSKGpuGuide, CSKGuide, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideGetData(CSKGpuGuide, CSKGuideData*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideCollect(CSKGpuGuide, CSKGuide, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideDiscard(CSKGpuGuide) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideUpdate(CSKGpuGuide, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideBuild(CSKGpuGuide, CSKGuideDesc const*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuGuideReset(CSKGpuGuide) CSK_NOEXCEPT {
    return false;
}
#endif

/* ------------------------------------------------------------ gpu deposits */

#if CSK_ENABLE_GPU
CSK_API CSKGpuDeposits cskNewGpuDeposits(CSKDevice d, CSKGpuDepositsDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuDeposits{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuDeposits: not a GPU device");
        check_desc(desc, "CSKGpuDepositsDesc: not initialized by cskGpuDepositsDescInit");
        check(desc->slots >= 1 && desc->slots <= INT_MAX &&
                  desc->capacity <= std::numeric_limits<uint32_t>::max(),
              "CSKGpuDepositsDesc: slots not in [1, INT_MAX], or capacity past 2^32 - 1");
        CSKGpuDepositsDesc dd = *desc;
        if (dd.capacity == 0)
            dd.capacity = dd.slots;
        return new CSKGpuDepositsImpl(d, dd);
    });
}

CSK_API void cskRetainGpuDeposits(CSKGpuDeposits g) CSK_NOEXCEPT {
    retain(g);
}
CSK_API void cskReleaseGpuDeposits(CSKGpuDeposits g) CSK_NOEXCEPT {
    csk::detail::release_object(g);
}

CSK_API bool cskGpuDepositsGetSlots(CSKGpuDeposits g, CSKGpuDepositSlots* slots) CSK_NOEXCEPT {
    if (!g || !slots)
        return false;
    *slots = g->slots();
    return true;
}

CSK_API bool cskGpuDepositsCompact(CSKGpuDeposits g, uint32_t count) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(count <= g->desc.slots, "cskGpuDepositsCompact: count past the slots");
        return g->compact(count);
    });
}

CSK_API bool cskGpuDepositsDownload(CSKGpuDeposits g, CSKPass p, uint32_t block) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(p != nullptr, "cskGpuDepositsDownload: null pass");
        check(p->desc.kind == CSK_PASS_PHOTONS && p->desc.record_bytes == g->desc.record_bytes &&
                  p->desc.timed == g->desc.timed,
              "cskGpuDepositsDownload: not a photon pass of the deposits' record_bytes and timing");
        return g->download(*p, block);
    });
}

CSK_API bool cskGpuDepositsGetArrays(CSKGpuDeposits g, CSKGpuDepositArrays* arrays) CSK_NOEXCEPT {
    if (!g || !arrays)
        return false;
    return guarded(g->device, false, [&] {
        *arrays = g->arrays();
        return true;
    });
}

CSK_API bool cskGpuDepositsClear(CSKGpuDeposits g) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->clear();
        return true;
    });
}

CSK_API bool cskGpuPhotonMapBuild(CSKGpuPhotonMap m, CSKGpuDepositArrays const* a,
                                  CSKRadiusDesc const* r) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        m->empty();
        check_desc(a, "CSKGpuDepositArrays: size < sizeof(CSKGpuDepositArrays)");
        check(!a->count || (a->nodes && (a->records || !a->record_bytes)),
              "cskGpuPhotonMapBuild: null arrays");
        check_build("cskGpuPhotonMapBuild", m, a->count, a->times != nullptr, r);
        m->build(*a, *r, "cskGpuPhotonMapBuild");
        return true;
    });
}

CSK_API bool cskGpuPhotonMapBuildDeposits(CSKGpuPhotonMap m, CSKGpuDeposits g,
                                          CSKRadiusDesc const* r) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        m->empty();
        check(g != nullptr, "cskGpuPhotonMapBuildDeposits: null deposits");
        check_device(m, g);
        CSKGpuDepositArrays const a = g->arrays(); // a failed store's failure
        check_build("cskGpuPhotonMapBuildDeposits", m, a.count, g->desc.timed, r);
        m->build(a, *r, "cskGpuPhotonMapBuildDeposits");
        g->empty();
        return true;
    });
}

CSK_API bool cskGpuPhotonMapRunPasses(CSKGpuPhotonMap m, CSKGpuDeposits g, CSKRadiusDesc const* r,
                                      uint64_t count, CSKPhotonRangeFunction trace,
                                      CSKPhotonRangeFunction use, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        char const* const what = "cskGpuPhotonMapRunPasses";
        csk::detail::Scope const s(*m->device->gpu);
        m->empty();
        check(g != nullptr, "cskGpuPhotonMapRunPasses: null deposits");
        check_device(m, g);
        check(trace && use, "cskGpuPhotonMapRunPasses: null function");
        check_build(what, m, count != 0, g->desc.timed, r); // as a build of any photons
        // After the host's functions, a Scope again (the store's Clear's own): the context they
        // may have changed, and a CUDA error of theirs left to them.
        csk::detail::run_passes(
            *m->device, g->run_photons, g->retrying, r->policy != CSK_RADIUS_KNN, count,
            [&] { m->empty(); },
            [&](uint64_t a, uint64_t b) {
                g->clear();
                trace(user, a, b);
            },
            [&] {
                csk::detail::Scope const back(*m->device->gpu);
                CSKGpuDepositArrays const a = g->arrays(); // a failed store's failure
                check_build(what, m, a.count, g->desc.timed, r);
                m->build(a, *r, what);
                g->empty();
            },
            [&](uint64_t a, uint64_t b) { use(user, a, b); });
        return true;
    });
}
#else
CSK_API CSKGpuDeposits cskNewGpuDeposits(CSKDevice d, CSKGpuDepositsDesc const*) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuDeposits(CSKGpuDeposits) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuDeposits(CSKGpuDeposits) CSK_NOEXCEPT {}
CSK_API bool cskGpuDepositsGetSlots(CSKGpuDeposits, CSKGpuDepositSlots*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuDepositsCompact(CSKGpuDeposits, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuDepositsDownload(CSKGpuDeposits, CSKPass, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuDepositsGetArrays(CSKGpuDeposits, CSKGpuDepositArrays*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuDepositsClear(CSKGpuDeposits) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapBuild(CSKGpuPhotonMap, CSKGpuDepositArrays const*,
                                  CSKRadiusDesc const*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapBuildDeposits(CSKGpuPhotonMap, CSKGpuDeposits,
                                          CSKRadiusDesc const*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapRunPasses(CSKGpuPhotonMap, CSKGpuDeposits, CSKRadiusDesc const*,
                                      uint64_t, CSKPhotonRangeFunction, CSKPhotonRangeFunction,
                                      void*) CSK_NOEXCEPT {
    return false;
}
#endif

/* --------------------------------------------------------------- gpu pairs */

#if CSK_ENABLE_GPU
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice d, uint32_t capacity) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuPairs{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuPairs: not a GPU device");
        return new CSKGpuPairsImpl(d, capacity);
    });
}

CSK_API void cskRetainGpuPairs(CSKGpuPairs p) CSK_NOEXCEPT {
    retain(p);
}
CSK_API void cskReleaseGpuPairs(CSKGpuPairs p) CSK_NOEXCEPT {
    csk::detail::release_object(p);
}

CSK_API bool cskGpuPairsGetData(CSKGpuPairs p, CSKGpuPairsData* data) CSK_NOEXCEPT {
    if (!p || !data)
        return false;
    *data = p->data();
    return true;
}

CSK_API bool cskGpuPhotonMapFindPairs(CSKGpuPhotonMap m, CSKGpuQueries const* q, CSKGpuPairs p,
                                      CSKPhotonRangeFunction use, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        check(p != nullptr, "cskGpuPhotonMapFindPairs: null pairs");
        check_device(m, p);
        check_queries(q);
        check(use != nullptr, "cskGpuPhotonMapFindPairs: null function");
        p->find(*m, *q, use, user);
        return true;
    });
}

CSK_API CSKGpuPicks cskNewGpuPicks(CSKDevice d) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuPicks{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuPicks: not a GPU device");
        return new CSKGpuPicksImpl(d);
    });
}

CSK_API void cskRetainGpuPicks(CSKGpuPicks p) CSK_NOEXCEPT {
    retain(p);
}
CSK_API void cskReleaseGpuPicks(CSKGpuPicks p) CSK_NOEXCEPT {
    csk::detail::release_object(p);
}

CSK_API bool cskGpuPhotonMapPick(CSKGpuPhotonMap m, CSKGpuQueries const* q, CSKGpuPickDesc const* d,
                                 CSKGpuGuide g, CSKGpuPicks p) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        csk::detail::Scope const s(*m->device->gpu);
        check(p != nullptr, "cskGpuPhotonMapPick: null picks");
        check_device(m, p);
        if (g)
            check_device(m, g);
        check_queries(q);
        check_desc(d, "CSKGpuPickDesc: size < sizeof(CSKGpuPickDesc)");
        check(d->kernel == CSK_KERNEL_CONE || d->kernel == CSK_KERNEL_UNIFORM,
              "CSKGpuPickDesc: an unknown kernel");
        check(d->energy.channels >= 1 && d->energy.channels <= 4,
              "CSKGpuPickDesc: energy channels not 1 to 4");
        check(!q->count || (d->u && d->index && d->scale),
              "CSKGpuPickDesc: null u, index or scale");
        check(aligned(d->u, d->u_stride) && aligned(d->index, d->index_stride) &&
                  aligned(d->scale, d->scale_stride) && aligned(d->credit, d->credit_stride) &&
                  aligned(d->count, 0),
              "CSKGpuPickDesc: a pointer or stride not a multiple of 4");
        CSKGpuPhotonMapData const md = m->data();
        uint32_t const rb = md.record_bytes;
        auto const within = [&](uint64_t offset, uint64_t bytes) {
            return offset % 4 == 0 && offset + bytes <= rb;
        };
        // An empty map's record, which may have no size, is not read.
        check(!md.count ||
                  (rb % 4 == 0 && within(d->energy.offset, 4 * uint64_t{d->energy.channels}) &&
                   (!d->credit || !g || within(d->guide_offset, 4))),
              "CSKGpuPickDesc: energy or guide cell beyond the record, or not at a multiple of 4");
        p->pick(*m, *q, *d, g);
        return true;
    });
}
#else
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice d, uint32_t) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuPairs(CSKGpuPairs) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuPairs(CSKGpuPairs) CSK_NOEXCEPT {}
CSK_API bool cskGpuPairsGetData(CSKGpuPairs, CSKGpuPairsData*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuPhotonMapFindPairs(CSKGpuPhotonMap, CSKGpuQueries const*, CSKGpuPairs,
                                      CSKPhotonRangeFunction, void*) CSK_NOEXCEPT {
    return false;
}
CSK_API CSKGpuPicks cskNewGpuPicks(CSKDevice d) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuPicks(CSKGpuPicks) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuPicks(CSKGpuPicks) CSK_NOEXCEPT {}
CSK_API bool cskGpuPhotonMapPick(CSKGpuPhotonMap, CSKGpuQueries const*, CSKGpuPickDesc const*,
                                 CSKGpuGuide, CSKGpuPicks) CSK_NOEXCEPT {
    return false;
}
#endif

/* --------------------------------------------------------------- gpu beams */

#if CSK_ENABLE_GPU
CSK_API CSKGpuBeams cskNewGpuBeams(CSKDevice d, CSKGpuBeamsDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuBeams{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuBeams: not a GPU device");
        check_desc(desc, "CSKGpuBeamsDesc: not initialized by cskGpuBeamsDescInit");
        check(desc->slots >= 1 && desc->slots <= INT_MAX &&
                  desc->capacity <= std::numeric_limits<uint32_t>::max(),
              "CSKGpuBeamsDesc: slots not in [1, INT_MAX], or capacity past 2^32 - 1");
        CSKGpuBeamsDesc bd = *desc;
        if (bd.capacity == 0)
            bd.capacity = bd.slots;
        return new CSKGpuBeamsImpl(d, bd);
    });
}

CSK_API void cskRetainGpuBeams(CSKGpuBeams b) CSK_NOEXCEPT {
    retain(b);
}
CSK_API void cskReleaseGpuBeams(CSKGpuBeams b) CSK_NOEXCEPT {
    csk::detail::release_object(b);
}

CSK_API bool cskGpuBeamsGetSlots(CSKGpuBeams b, CSKGpuBeamSlots* slots) CSK_NOEXCEPT {
    if (!b || !slots)
        return false;
    *slots = b->slots();
    return true;
}

CSK_API bool cskGpuBeamsCompact(CSKGpuBeams b) CSK_NOEXCEPT {
    if (!b)
        return false;
    return guarded(b->device, false, [&] {
        b->compact();
        return true;
    });
}

CSK_API bool cskGpuBeamsDownload(CSKGpuBeams b, CSKPass p, uint32_t block) CSK_NOEXCEPT {
    if (!b)
        return false;
    return guarded(b->device, false, [&] {
        check(p != nullptr, "cskGpuBeamsDownload: null pass");
        check(p->desc.kind == CSK_PASS_BEAMS && p->desc.record_bytes == b->desc.record_bytes &&
                  p->desc.timed == b->desc.timed,
              "cskGpuBeamsDownload: not a beam pass of the beams' record_bytes and timing");
        return b->download(*p, block);
    });
}

CSK_API bool cskGpuBeamsGetArrays(CSKGpuBeams b, CSKGpuBeamArrays* arrays) CSK_NOEXCEPT {
    if (!b || !arrays)
        return false;
    *arrays = b->arrays();
    return true;
}

CSK_API bool cskGpuBeamsClear(CSKGpuBeams b) CSK_NOEXCEPT {
    if (!b)
        return false;
    return guarded(b->device, false, [&] {
        b->clear();
        return true;
    });
}
#else
CSK_API CSKGpuBeams cskNewGpuBeams(CSKDevice d, CSKGpuBeamsDesc const*) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuBeams(CSKGpuBeams) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuBeams(CSKGpuBeams) CSK_NOEXCEPT {}
CSK_API bool cskGpuBeamsGetSlots(CSKGpuBeams, CSKGpuBeamSlots*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamsCompact(CSKGpuBeams) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamsDownload(CSKGpuBeams, CSKPass, uint32_t) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamsGetArrays(CSKGpuBeams, CSKGpuBeamArrays*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuBeamsClear(CSKGpuBeams) CSK_NOEXCEPT {
    return false;
}
#endif

/* ---------------------------------------------------------- gpu cull masks */

#if CSK_ENABLE_GPU
CSK_API CSKGpuCullMask cskNewGpuCullMask(CSKDevice d, float radius) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuCullMask{}, [&] {
        check(d->gpu != nullptr, "cskNewGpuCullMask: not a GPU device");
        check(cull_radius(radius),
              "cskNewGpuCullMask: radius not finite and > 0, or too small to invert");
        return new CSKGpuCullMaskImpl(d, radius);
    });
}

CSK_API void cskRetainGpuCullMask(CSKGpuCullMask m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseGpuCullMask(CSKGpuCullMask m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskGpuCullMaskClear(CSKGpuCullMask m) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->clear();
        return true;
    });
}

CSK_API bool cskGpuCullMaskGetData(CSKGpuCullMask m, CSKCullMaskData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = {static_cast<uint32_t*>(m->bits.get()), m->inv_cell};
    return true;
}
#else
CSK_API CSKGpuCullMask cskNewGpuCullMask(CSKDevice d, float) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
    return nullptr;
}
CSK_API void cskRetainGpuCullMask(CSKGpuCullMask) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuCullMask(CSKGpuCullMask) CSK_NOEXCEPT {}
CSK_API bool cskGpuCullMaskClear(CSKGpuCullMask) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskGpuCullMaskGetData(CSKGpuCullMask, CSKCullMaskData*) CSK_NOEXCEPT {
    return false;
}
#endif

/* ------------------------------------------------------------------ passes */

CSK_API CSKPass cskNewPass(CSKDevice d, CSKPassDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKPass{}, [&]() -> CSKPass {
        check_cpu(d, "cskNewPass: a GPU device");
        check_desc(desc, "CSKPassDesc: not initialized by cskPassDescInit");
        check(desc->kind == CSK_PASS_PHOTONS || desc->kind == CSK_PASS_BEAMS,
              "CSKPassDesc: unknown kind");
        check(desc->capacity >= 0, "CSKPassDesc: capacity < 0");
        return new CSKPassImpl(d, *desc);
    });
}

CSK_API void cskRetainPass(CSKPass p) CSK_NOEXCEPT {
    retain(p);
}
CSK_API void cskReleasePass(CSKPass p) CSK_NOEXCEPT {
    csk::detail::release_object(p);
}

CSK_API bool cskPassAppend(CSKPass p, uint32_t block, void const* headers, void const* records,
                           CSKPhotonTime const* times, uint32_t n) CSK_NOEXCEPT {
    if (!p)
        return false;
    return guarded(p->device, false, [&] {
        if (n == 0)
            return !p->failed();
        check(headers && (records || p->desc.record_bytes == 0) && (times || !p->desc.timed),
              "cskPassAppend: null array");
        return p->append(block, headers, records, times, n);
    });
}

CSK_API int64_t cskPassCount(CSKPass p) CSK_NOEXCEPT {
    return p ? p->count() : 0;
}
CSK_API bool cskPassFailed(CSKPass p) CSK_NOEXCEPT {
    return p && p->failed();
}
CSK_API int64_t cskPassCapacity(CSKPass p) CSK_NOEXCEPT {
    return p ? p->capacity : 0;
}

/* ------------------------------------------------------------- photon maps */

CSK_API CSKPhotonMap cskNewPhotonMap(CSKDevice d) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKPhotonMap{}, [&] {
        check_cpu(d, "cskNewPhotonMap: a GPU device");
        return new CSKPhotonMapImpl(d);
    });
}

CSK_API void cskRetainPhotonMap(CSKPhotonMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleasePhotonMap(CSKPhotonMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskPhotonMapBuild(CSKPhotonMap m, CSKPass p, CSKRadiusDesc const* r) CSK_NOEXCEPT {
    return cskPhotonMapBuildWith(m, p, r, nullptr);
}

CSK_API bool cskPhotonMapBuildWith(CSKPhotonMap m, CSKPass p, CSKRadiusDesc const* r,
                                   CSKDevice gpu) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check_build(m, p, r);
        check(!gpu || gpu->gpu, "cskPhotonMapBuildWith: not a GPU device");
        m->build(*p, *r, gpu);
        return true;
    });
}

CSK_API bool cskPhotonMapRunPasses(CSKPhotonMap m, CSKPass p, CSKRadiusDesc const* r,
                                   uint64_t count, CSKPhotonRangeFunction trace,
                                   CSKPhotonRangeFunction use, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check_build(m, p, r);
        check(trace && use, "cskPhotonMapRunPasses: null function");
        m->run(*p, *r, count, trace, use, user);
        return true;
    });
}

CSK_API void cskPhotonMapClear(CSKPhotonMap m) CSK_NOEXCEPT {
    if (m)
        m->clear();
}

CSK_API bool cskPhotonMapGetData(CSKPhotonMap m, CSKPhotonMapData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}

CSK_API bool cskPhotonMapGetBounds(CSKPhotonMap m, float lo[3], float hi[3]) CSK_NOEXCEPT {
    if (!m || !lo || !hi)
        return false;
    m->bounds(lo, hi);
    return true;
}

CSK_API bool cskPhotonMapGather(CSKPhotonMap m, CSKQuery const* q, CSKKernel k,
                                CSKGatherFunction visit, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(q && visit, "cskPhotonMapGather: null query or callback");
        check(k == CSK_KERNEL_CONE || k == CSK_KERNEL_UNIFORM,
              "cskPhotonMapGather: unknown kernel");
        m->gather(*q, k, visit, user);
        return true;
    });
}

/* -------------------------------------------------------------- cull masks */

CSK_API CSKCullMask cskNewCullMask(CSKDevice d, float radius) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKCullMask{}, [&] {
        check_cpu(d, "cskNewCullMask: a GPU device");
        check(cull_radius(radius),
              "cskNewCullMask: radius not finite and > 0, or too small to invert");
        return new CSKCullMaskImpl(d, radius);
    });
}

CSK_API void cskRetainCullMask(CSKCullMask m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseCullMask(CSKCullMask m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskCullMaskClear(CSKCullMask m) CSK_NOEXCEPT {
    if (!m)
        return false;
    m->clear();
    return true;
}

CSK_API bool cskCullMaskGetData(CSKCullMask m, CSKCullMaskData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = {m->bits.data(), m->inv_cell};
    return true;
}

CSK_API bool cskCullMaskMark(CSKCullMask m, float const x[3], float r) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(x != nullptr, "cskCullMaskMark: null point");
        csk::CullMaskView{m->bits.data(), m->inv_cell}.mark({x[0], x[1], x[2]}, r);
        return true;
    });
}

CSK_API bool cskCullMaskKeeps(CSKCullMask m, float const x[3]) CSK_NOEXCEPT {
    if (!m)
        return true;
    return guarded(m->device, true, [&] {
        check(x != nullptr, "cskCullMaskKeeps: null point");
        return csk::CullMaskView{m->bits.data(), m->inv_cell}.keeps({x[0], x[1], x[2]});
    });
}

/* ------------------------------------------------------------------ guides */

CSK_API CSKGuide cskNewGuide(CSKDevice d) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGuide{}, [&] {
        check_cpu(d, "cskNewGuide: a GPU device");
        return new CSKGuideImpl(d);
    });
}

CSK_API void cskRetainGuide(CSKGuide g) CSK_NOEXCEPT {
    retain(g);
}
CSK_API void cskReleaseGuide(CSKGuide g) CSK_NOEXCEPT {
    csk::detail::release_object(g);
}

CSK_API bool cskGuideBuild(CSKGuide g, CSKGuideDesc const* desc) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->clear();
        check_desc(desc, "CSKGuideDesc: not initialized by cskGuideDescInit");
        g->build(*desc);
        return true;
    });
}

CSK_API bool cskGuideUpdate(CSKGuide g, uint32_t pass) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(pass >= 1, "cskGuideUpdate: pass < 1");
        g->update(pass);
        return true;
    });
}

CSK_API bool cskGuideReset(CSKGuide g) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->reset();
        return true;
    });
}

CSK_API bool cskGuideAddFeedback(CSKGuide g, CSKChannel c, void const* fixed,
                                 uint32_t n) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(c == CSK_CHANNEL_SURFACE || c == CSK_CHANNEL_BEAM,
              "cskGuideAddFeedback: unknown channel");
        check(fixed || n == 0, "cskGuideAddFeedback: null credits");
        g->add_feedback(c, fixed, n);
        return true;
    });
}

CSK_API bool cskGuideGetData(CSKGuide g, CSKGuideData* data) CSK_NOEXCEPT {
    if (!g || !data)
        return false;
    *data = g->data();
    return true;
}

CSK_API size_t cskGuideStore(CSKGuide g, void* buffer, size_t size) CSK_NOEXCEPT {
    if (!g)
        return 0;
    return guarded(g->device, size_t{0}, [&] {
        check(buffer || size == 0, "cskGuideStore: null buffer");
        return g->store(buffer, size);
    });
}

CSK_API bool cskGuideLoad(CSKGuide g, void const* buffer, size_t size) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(buffer || size == 0, "cskGuideLoad: null buffer");
        g->load(buffer, size);
        return true;
    });
}

CSK_API bool cskGuideDebugImage(CSKGuide g, float* out, uint32_t* width,
                                uint32_t* height) CSK_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(width && height, "cskGuideDebugImage: null size");
        g->debug_image(out, width, height);
        return true;
    });
}

/* ------------------------------------------------------------------- beams */

#if CSK_ENABLE_BEAMS
CSK_API CSKBeamMap cskNewBeamMap(CSKDevice d, CSKBeamMapDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKBeamMap{}, [&] {
        check_cpu(d, "cskNewBeamMap: a GPU device");
        check_desc(desc, "CSKBeamMapDesc: not initialized by cskBeamMapDescInit");
        // The time widths' arithmetic is in int (set_time_radii); a scene takes these three
        // qualities.
        check(desc->np >= 1 && desc->np <= (INT_MAX - 3) / 6,
              "CSKBeamMapDesc: np < 1 or > (INT_MAX - 3) / 6");
        check(desc->rtc_build_quality <= 2, // RTC_BUILD_QUALITY_HIGH
              "CSKBeamMapDesc: rtc_build_quality not LOW, MEDIUM or HIGH");
        check_footprint(desc->pixel_footprint, "CSKBeamMapDesc");
        return new CSKBeamMapImpl(d, *desc);
    });
}

CSK_API void cskRetainBeamMap(CSKBeamMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseBeamMap(CSKBeamMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskBeamMapBuild(CSKBeamMap m, CSKPass p, float max_radius) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->clear();
        check(p != nullptr, "cskBeamMapBuild: null pass");
        check_device(m, p);
        check(p->desc.kind == CSK_PASS_BEAMS, "cskBeamMapBuild: not a beam pass");
        check(max_radius > 0.0f, "cskBeamMapBuild: max_radius <= 0");
        m->build(*p, max_radius);
        return true;
    });
}

CSK_API void cskBeamMapClear(CSKBeamMap m) CSK_NOEXCEPT {
    if (m)
        m->clear();
}

CSK_API bool cskBeamMapGetData(CSKBeamMap m, CSKBeamMapData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}

CSK_API bool cskBeamMapGather(CSKBeamMap m, CSKBeamQuery const* q, CSKBeamVisitFunction visit,
                              void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(q && visit, "cskBeamMapGather: null query or callback");
        m->gather(*q, visit, user);
        return true;
    });
}
#else
CSK_API CSKBeamMap cskNewBeamMap(CSKDevice d, CSKBeamMapDesc const*) CSK_NOEXCEPT {
    if (d)
        d->record(CSK_ERROR_UNSUPPORTED, "this build has no beams (CAUSTICSKIT_ENABLE_BEAMS)");
    return nullptr;
}
CSK_API void cskRetainBeamMap(CSKBeamMap) CSK_NOEXCEPT {}
CSK_API void cskReleaseBeamMap(CSKBeamMap) CSK_NOEXCEPT {}
CSK_API bool cskBeamMapBuild(CSKBeamMap, CSKPass, float) CSK_NOEXCEPT {
    return false;
}
CSK_API void cskBeamMapClear(CSKBeamMap) CSK_NOEXCEPT {}
CSK_API bool cskBeamMapGetData(CSKBeamMap, CSKBeamMapData*) CSK_NOEXCEPT {
    return false;
}
CSK_API bool cskBeamMapGather(CSKBeamMap, CSKBeamQuery const*, CSKBeamVisitFunction,
                              void*) CSK_NOEXCEPT {
    return false;
}
#endif

#if !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif

CSK_API_NAMESPACE_END
