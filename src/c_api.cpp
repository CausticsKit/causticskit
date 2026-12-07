// The C ABI's entry points: validate, call the device, and turn exceptions into errors.
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "cull_mask.h"
#include "device.h"
#include "guiding.h"
#include "object.h"
#include "pass.h"
#include "photon_map.h"
#if OC_ENABLE_BEAMS
#include "beam_map.h"
#endif
#include <opencaustics/opencaustics_gpu.h>
#if OC_ENABLE_GPU
#include "gpu/deposits.h"
#include "gpu/guide.h"
#include "gpu/photon_map.h"
#if OC_ENABLE_BEAMS
#include "gpu/beam_map.h"
#endif
#endif

OC_API_NAMESPACE_BEGIN

namespace {

// Runs f, recording what it throws on `d` (if any) for the calling thread and returning
// `fallback`.
template <class R, class F> R guarded(OCDeviceImpl* d, R fallback, F&& f) noexcept {
    try {
        return f();
    } catch (oc::detail::Failure const& e) {
        if (d)
            d->record(e.code, e.what());
    } catch (std::bad_alloc const&) {
        if (d)
            d->record(OC_ERROR_OUT_OF_MEMORY, "out of memory");
    } catch (std::exception const& e) {
        if (d)
            d->record(OC_ERROR_UNKNOWN, e.what());
    } catch (...) {
        if (d)
            d->record(OC_ERROR_UNKNOWN, "unknown exception");
    }
    return fallback;
}

void check(bool ok, char const* message) {
    if (!ok)
        throw oc::detail::Failure(OC_ERROR_INVALID_ARGUMENT, message);
}

template <class T> void check_desc(T const* desc, char const* message) {
    check(desc && desc->size >= sizeof(T), message);
}

// Objects given to one call must share a device.
void check_device(oc::detail::Object const* a, oc::detail::Object const* b) {
    check(a->device == b->device, "the objects belong to different devices");
}

// The CPU's objects belong to CPU devices (critic G18).
void check_cpu(OCDevice d, char const* message) {
    check(!d->gpu, message);
}

#if OC_ENABLE_GPU
// A GPU map's device and desc (plan-m3 2.3; critic G15: OptiX's limits on the device).
void check_map(OCDevice d, OCGpuMapDesc const* desc, char const* message) {
    check(d->gpu != nullptr, message);
    check_desc(desc, "OCGpuMapDesc: not initialized by ocGpuMapDescInit");
    check(desc->accel >= OC_GPU_ACCEL_IAS && desc->accel <= OC_GPU_ACCEL_NONE,
          "OCGpuMapDesc: unknown accel");
    oc::detail::Gpu const& g = *d->gpu;
    check(desc->accel == OC_GPU_ACCEL_NONE || g.desc.optix_context,
          "OCGpuMapDesc: an acceleration structure on a device without an OptiX context");
    check(desc->accel != OC_GPU_ACCEL_IAS ||
              (desc->sbt_offset <= g.max_sbt_offset &&
               (g.visibility_mask_bits >= 32 ||
                desc->visibility_mask >> g.visibility_mask_bits == 0)),
          "OCGpuMapDesc: sbt_offset or visibility_mask past OptiX's limits");
}
#endif

template <class T> void retain(T* o) noexcept {
    if (o)
        o->refs.fetch_add(1, std::memory_order_relaxed);
}

void check_radius(OCRadiusDesc const* r) {
    check_desc(r, "OCRadiusDesc: not initialized by ocRadiusDescInit");
    check(r->policy >= OC_RADIUS_KNN && r->policy <= OC_RADIUS_DEPOSITED,
          "OCRadiusDesc: unknown policy");
    check(r->knn >= 1 && r->max_radius > 0.0f, "OCRadiusDesc: knn < 1 or max_radius <= 0");
    if (r->policy == OC_RADIUS_GLOBAL)
        check(r->r0 > 0.0f && r->r0 < 3.40282347e38f && r->alpha > 0.0f && r->alpha <= 1.0f &&
                  (r->dims == 2 || r->dims == 3),
              "OCRadiusDesc: Global needs 0 < r0 < inf, 0 < alpha <= 1, dims 2 or 3");
}

// A photon map build's arguments, after emptying the map.
void check_build(OCPhotonMap m, OCPass p, OCRadiusDesc const* r) {
    m->clear();
    check(p != nullptr, "ocPhotonMapBuild: null pass");
    check_device(m, p);
    check(p->desc.kind == OC_PASS_PHOTONS, "ocPhotonMapBuild: not a photon pass");
    check_radius(r);
}

#if OC_ENABLE_GPU
// A device build's arguments, after emptying the map: n deposits, timed or not (plan-m3 2.3).
void check_build(char const* what, OCGpuPhotonMap m, uint32_t n, bool timed,
                 OCRadiusDesc const* r) {
    check_radius(r);
    if (r->policy != OC_RADIUS_GLOBAL && r->policy != OC_RADIUS_DEPOSITED)
        throw oc::detail::Failure(OC_ERROR_UNSUPPORTED,
                                  std::string(what) + ": Knn and PerQuery radii need the CPU map");
    if (timed) // PLAN.md 3.3, as ocPhotonMapBuild
        throw oc::detail::Failure(OC_ERROR_UNSUPPORTED,
                                  std::string(what) + ": timed deposits take the Knn policy only");
    oc::detail::GpuMap::check_capacity(*m->device->gpu, m->desc(), what, "deposits", n);
}
#endif

// The calling thread's last failed device creation, for ocGetDeviceError(NULL), and the one it
// returned; a GPU device's messages are made at the failure, so they are copied. Trivially
// destructible, as device.cpp's thread state.
struct CreationError {
    OCError code = OC_ERROR_NONE;
    char message[192] = "";
};
thread_local CreationError t_creation, t_taken;

OCDevice creation_failed(OCDeviceDesc const* desc, OCError code, char const* message) {
    t_creation.code = code;
    std::snprintf(t_creation.message, sizeof(t_creation.message), "%s", message);
    if (desc && desc->error)
        desc->error(desc->error_user, code, OC_SEVERITY_ERROR, message);
    return nullptr;
}

} // namespace

#if !defined(OPENCAUSTICS_API_NAMESPACE)
extern "C" {
#endif

OC_API uint32_t ocGetVersion(void) OC_NOEXCEPT {
    return OC_VERSION;
}
OC_API char const* ocGetVersionString(void) OC_NOEXCEPT {
    return OC_VERSION_STRING;
}

OC_API OCDevice ocNewDevice(OCDeviceDesc const* desc) OC_NOEXCEPT {
    if (!desc)
        return creation_failed(nullptr, OC_ERROR_INVALID_ARGUMENT, "null OCDeviceDesc");
    if (desc->size < sizeof(OCDeviceDesc)) {
        // Only a desc this long can be trusted to hold the callback.
        bool const callback = desc->size >= offsetof(OCDeviceDesc, memory);
        return creation_failed(callback ? desc : nullptr, OC_ERROR_INVALID_ARGUMENT,
                               "OCDeviceDesc: not initialized by ocDeviceDescInit");
    }
    if (desc->view_version != OC_VIEW_VERSION)
        return creation_failed(desc, OC_ERROR_VERSION_MISMATCH,
                               "the host was compiled against another OC_VIEW_VERSION");
    if (desc->memory_budget < OC_MEMORY_BUDGET_AUTO ||
        desc->threads > static_cast<uint32_t>(INT_MAX))
        return creation_failed(desc, OC_ERROR_INVALID_ARGUMENT,
                               "OCDeviceDesc: memory_budget < -1 or threads > INT_MAX");
    try {
        return new OCDeviceImpl(*desc);
    } catch (...) {
        return creation_failed(desc, OC_ERROR_OUT_OF_MEMORY, "device creation failed");
    }
}

OC_API void ocRetainDevice(OCDevice d) OC_NOEXCEPT {
    if (d)
        d->refs.fetch_add(1, std::memory_order_relaxed);
}

OC_API void ocReleaseDevice(OCDevice d) OC_NOEXCEPT {
    if (d)
        oc::detail::release(d);
}

OC_API OCError ocGetDeviceError(OCDevice d, char const** message) OC_NOEXCEPT {
    if (!d) {
        t_taken = std::exchange(t_creation, CreationError{});
        if (message)
            *message = t_taken.message;
        return t_taken.code;
    }
    return d->take_error(message);
}

OC_API bool ocDeviceSupports(OCDevice d, char const* feature) OC_NOEXCEPT {
    if (!d || !feature)
        return false;
    if (std::strcmp(feature, "beams") == 0)
        return OC_ENABLE_BEAMS != 0;
    if (std::strcmp(feature, "gpu") == 0)
        return OC_ENABLE_GPU != 0;
    if (std::strcmp(feature, "tbb") == 0)
        return OC_TASKING_TBB != 0;
    return false;
}

OC_API bool ocDeviceSetMemoryBudget(OCDevice d, int64_t bytes) OC_NOEXCEPT {
    if (!d)
        return false;
    return guarded(d, false, [&] {
        check(bytes >= OC_MEMORY_BUDGET_AUTO, "ocDeviceSetMemoryBudget: bytes < -1");
#if OC_ENABLE_GPU
        // What the device holds is not free, and counts against the budget once.
        if (d->gpu && bytes == OC_MEMORY_BUDGET_AUTO)
            bytes = oc::detail::automatic_gpu_budget(*d->gpu) + d->bytes();
#endif
        d->set_budget(bytes);
        return true;
    });
}

OC_API bool ocDeviceGetStat(OCDevice d, char const* name, double* value) OC_NOEXCEPT {
    if (!d || !name || !value)
        return false;
    return guarded(d, false, [&] { return d->stat(name, *value); });
}

/* --------------------------------------------------------------------- gpu */

OC_API OCDevice ocNewGpuDevice(OCDevice parent, OCGpuDeviceDesc const* desc) OC_NOEXCEPT {
    OCDeviceDesc d;
    ocDeviceDescInit(&d);
    if (parent) {
        d.error = parent->desc.error;
        d.error_user = parent->desc.error_user;
    }
#if OC_ENABLE_GPU
    if (!desc || desc->size < sizeof(OCGpuDeviceDesc))
        return creation_failed(&d, OC_ERROR_INVALID_ARGUMENT,
                               "OCGpuDeviceDesc: not initialized by ocGpuDeviceDescInit");
    if (desc->error) {
        d.error = desc->error;
        d.error_user = desc->error_user;
    }
    if (desc->view_version != OC_VIEW_VERSION)
        return creation_failed(&d, OC_ERROR_VERSION_MISMATCH,
                               "the host was compiled against another OC_VIEW_VERSION");
    if (parent && parent->gpu)
        return creation_failed(&d, OC_ERROR_INVALID_ARGUMENT,
                               "ocNewGpuDevice: the parent is a GPU device");
    if (desc->memory_budget < OC_MEMORY_BUDGET_AUTO || !desc->alloc != !desc->free)
        return creation_failed(&d, OC_ERROR_INVALID_ARGUMENT,
                               "OCGpuDeviceDesc: memory_budget < -1, or alloc without free or "
                               "the reverse");
    try {
        return oc::detail::new_gpu_device(parent, *desc, d);
    } catch (oc::detail::Failure const& e) {
        return creation_failed(&d, e.code, e.what());
    } catch (...) {
        return creation_failed(&d, OC_ERROR_OUT_OF_MEMORY, "device creation failed");
    }
#else
    (void)desc;
    return creation_failed(&d, OC_ERROR_UNSUPPORTED,
                           "this build has no GPU runtime (OPENCAUSTICS_ENABLE_GPU)");
#endif
}

#if OC_ENABLE_GPU
OC_API OCGpuPhotonMap ocNewGpuPhotonMap(OCDevice d, OCGpuMapDesc const* desc) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCGpuPhotonMap{}, [&] {
        check_map(d, desc, "ocNewGpuPhotonMap: a CPU device");
        return new OCGpuPhotonMapImpl(d, *desc);
    });
}

OC_API void ocRetainGpuPhotonMap(OCGpuPhotonMap m) OC_NOEXCEPT {
    retain(m);
}
OC_API void ocReleaseGpuPhotonMap(OCGpuPhotonMap m) OC_NOEXCEPT {
    oc::detail::release_object(m);
}

OC_API bool ocGpuPhotonMapUpload(OCGpuPhotonMap m, OCPhotonMap cpu) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(cpu != nullptr, "ocGpuPhotonMapUpload: null map");
        m->upload(*cpu);
        return true;
    });
}

OC_API void ocGpuPhotonMapClear(OCGpuPhotonMap m) OC_NOEXCEPT {
    if (m)
        m->clear();
}

OC_API bool ocGpuPhotonMapGetData(OCGpuPhotonMap m, OCGpuPhotonMapData* data) OC_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}
#else
OC_API OCGpuPhotonMap ocNewGpuPhotonMap(OCDevice d, OCGpuMapDesc const*) OC_NOEXCEPT {
    if (d)
        d->record(OC_ERROR_UNSUPPORTED, "this build has no GPU runtime (OPENCAUSTICS_ENABLE_GPU)");
    return nullptr;
}
OC_API void ocRetainGpuPhotonMap(OCGpuPhotonMap) OC_NOEXCEPT {}
OC_API void ocReleaseGpuPhotonMap(OCGpuPhotonMap) OC_NOEXCEPT {}
OC_API bool ocGpuPhotonMapUpload(OCGpuPhotonMap, OCPhotonMap) OC_NOEXCEPT {
    return false;
}
OC_API void ocGpuPhotonMapClear(OCGpuPhotonMap) OC_NOEXCEPT {}
OC_API bool ocGpuPhotonMapGetData(OCGpuPhotonMap, OCGpuPhotonMapData*) OC_NOEXCEPT {
    return false;
}
#endif

#if OC_ENABLE_GPU && OC_ENABLE_BEAMS
OC_API OCGpuBeamMap ocNewGpuBeamMap(OCDevice d, OCGpuMapDesc const* desc) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCGpuBeamMap{}, [&] {
        check_map(d, desc, "ocNewGpuBeamMap: a CPU device");
        return new OCGpuBeamMapImpl(d, *desc);
    });
}

OC_API void ocRetainGpuBeamMap(OCGpuBeamMap m) OC_NOEXCEPT {
    retain(m);
}
OC_API void ocReleaseGpuBeamMap(OCGpuBeamMap m) OC_NOEXCEPT {
    oc::detail::release_object(m);
}

OC_API bool ocGpuBeamMapUpload(OCGpuBeamMap m, OCBeamMap cpu) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(cpu != nullptr, "ocGpuBeamMapUpload: null map");
        m->upload(cpu->data());
        return true;
    });
}

OC_API void ocGpuBeamMapClear(OCGpuBeamMap m) OC_NOEXCEPT {
    if (m)
        m->clear();
}

OC_API bool ocGpuBeamMapGetData(OCGpuBeamMap m, OCGpuBeamMapData* data) OC_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}
#else
OC_API OCGpuBeamMap ocNewGpuBeamMap(OCDevice d, OCGpuMapDesc const*) OC_NOEXCEPT {
    if (d)
        d->record(OC_ERROR_UNSUPPORTED, "this build has no GPU runtime or no beams "
                                        "(OPENCAUSTICS_ENABLE_GPU, OPENCAUSTICS_ENABLE_BEAMS)");
    return nullptr;
}
OC_API void ocRetainGpuBeamMap(OCGpuBeamMap) OC_NOEXCEPT {}
OC_API void ocReleaseGpuBeamMap(OCGpuBeamMap) OC_NOEXCEPT {}
OC_API bool ocGpuBeamMapUpload(OCGpuBeamMap, OCBeamMap) OC_NOEXCEPT {
    return false;
}
OC_API void ocGpuBeamMapClear(OCGpuBeamMap) OC_NOEXCEPT {}
OC_API bool ocGpuBeamMapGetData(OCGpuBeamMap, OCGpuBeamMapData*) OC_NOEXCEPT {
    return false;
}
#endif

/* -------------------------------------------------------------- gpu guides */

#if OC_ENABLE_GPU
OC_API OCGpuGuide ocNewGpuGuide(OCDevice d) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCGpuGuide{}, [&] {
        check(d->gpu != nullptr, "ocNewGpuGuide: not a GPU device");
        return new OCGpuGuideImpl(d);
    });
}

OC_API void ocRetainGpuGuide(OCGpuGuide g) OC_NOEXCEPT {
    retain(g);
}
OC_API void ocReleaseGpuGuide(OCGpuGuide g) OC_NOEXCEPT {
    oc::detail::release_object(g);
}

OC_API bool ocGpuGuideUpload(OCGpuGuide g, OCGuide cpu, uint32_t parts) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(cpu != nullptr, "ocGpuGuideUpload: null guide");
        check((parts & ~(OC_GPU_GUIDE_EMISSION | OC_GPU_GUIDE_FEEDBACK)) == 0,
              "ocGpuGuideUpload: unknown parts");
        g->upload(*cpu, parts);
        return true;
    });
}

OC_API bool ocGpuGuideGetData(OCGpuGuide g, OCGuideData* data) OC_NOEXCEPT {
    if (!g || !data)
        return false;
    *data = g->data();
    return true;
}

OC_API bool ocGpuGuideCollect(OCGpuGuide g, OCGuide cpu, uint32_t channels) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(cpu != nullptr, "ocGpuGuideCollect: null guide");
        check((channels & ~(1u << OC_CHANNEL_SURFACE | 1u << OC_CHANNEL_BEAM)) == 0,
              "ocGpuGuideCollect: unknown channels");
        g->collect(*cpu, channels);
        return true;
    });
}

OC_API bool ocGpuGuideDiscard(OCGpuGuide g) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->discard();
        return true;
    });
}
#else
OC_API OCGpuGuide ocNewGpuGuide(OCDevice d) OC_NOEXCEPT {
    if (d)
        d->record(OC_ERROR_UNSUPPORTED, "this build has no GPU runtime (OPENCAUSTICS_ENABLE_GPU)");
    return nullptr;
}
OC_API void ocRetainGpuGuide(OCGpuGuide) OC_NOEXCEPT {}
OC_API void ocReleaseGpuGuide(OCGpuGuide) OC_NOEXCEPT {}
OC_API bool ocGpuGuideUpload(OCGpuGuide, OCGuide, uint32_t) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuGuideGetData(OCGpuGuide, OCGuideData*) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuGuideCollect(OCGpuGuide, OCGuide, uint32_t) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuGuideDiscard(OCGpuGuide) OC_NOEXCEPT {
    return false;
}
#endif

/* ------------------------------------------------------------ gpu deposits */

#if OC_ENABLE_GPU
OC_API OCGpuDeposits ocNewGpuDeposits(OCDevice d, OCGpuDepositsDesc const* desc) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCGpuDeposits{}, [&] {
        check(d->gpu != nullptr, "ocNewGpuDeposits: not a GPU device");
        check_desc(desc, "OCGpuDepositsDesc: not initialized by ocGpuDepositsDescInit");
        check(desc->slots >= 1 && desc->slots <= INT_MAX &&
                  desc->capacity <= std::numeric_limits<uint32_t>::max(),
              "OCGpuDepositsDesc: slots not in [1, INT_MAX], or capacity past 2^32 - 1");
        OCGpuDepositsDesc dd = *desc;
        if (dd.capacity == 0)
            dd.capacity = dd.slots;
        return new OCGpuDepositsImpl(d, dd);
    });
}

OC_API void ocRetainGpuDeposits(OCGpuDeposits g) OC_NOEXCEPT {
    retain(g);
}
OC_API void ocReleaseGpuDeposits(OCGpuDeposits g) OC_NOEXCEPT {
    oc::detail::release_object(g);
}

OC_API bool ocGpuDepositsGetSlots(OCGpuDeposits g, OCGpuDepositSlots* slots) OC_NOEXCEPT {
    if (!g || !slots)
        return false;
    *slots = g->slots();
    return true;
}

OC_API bool ocGpuDepositsCompact(OCGpuDeposits g, uint32_t count) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(count <= g->desc.slots, "ocGpuDepositsCompact: count past the slots");
        g->compact(count);
        return true;
    });
}

OC_API bool ocGpuDepositsDownload(OCGpuDeposits g, OCPass p, uint32_t block) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(p != nullptr, "ocGpuDepositsDownload: null pass");
        check(p->desc.kind == OC_PASS_PHOTONS && p->desc.record_bytes == g->desc.record_bytes &&
                  p->desc.timed == g->desc.timed,
              "ocGpuDepositsDownload: not a photon pass of the deposits' record_bytes and timing");
        return g->download(*p, block);
    });
}

OC_API bool ocGpuDepositsGetArrays(OCGpuDeposits g, OCGpuDepositArrays* arrays) OC_NOEXCEPT {
    if (!g || !arrays)
        return false;
    return guarded(g->device, false, [&] {
        *arrays = g->arrays();
        return true;
    });
}

OC_API bool ocGpuDepositsClear(OCGpuDeposits g) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->clear();
        return true;
    });
}

OC_API bool ocGpuPhotonMapBuild(OCGpuPhotonMap m, OCGpuDepositArrays const* a,
                                OCRadiusDesc const* r) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        oc::detail::Scope const s(*m->device->gpu);
        m->empty();
        check_desc(a, "OCGpuDepositArrays: size < sizeof(OCGpuDepositArrays)");
        check(!a->count || (a->nodes && (a->records || !a->record_bytes)),
              "ocGpuPhotonMapBuild: null arrays");
        check_build("ocGpuPhotonMapBuild", m, a->count, a->times != nullptr, r);
        m->build(*a, nullptr, *r);
        return true;
    });
}

OC_API bool ocGpuPhotonMapBuildDeposits(OCGpuPhotonMap m, OCGpuDeposits g,
                                        OCRadiusDesc const* r) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        oc::detail::Scope const s(*m->device->gpu);
        m->empty();
        check(g != nullptr, "ocGpuPhotonMapBuildDeposits: null deposits");
        check_device(m, g);
        OCGpuDepositArrays const a = g->arrays(); // a failed store's OC_ERROR_CAPACITY
        check_build("ocGpuPhotonMapBuildDeposits", m, a.count, g->desc.timed, r);
        m->build(a, g, *r);
        return true;
    });
}
#else
OC_API OCGpuDeposits ocNewGpuDeposits(OCDevice d, OCGpuDepositsDesc const*) OC_NOEXCEPT {
    if (d)
        d->record(OC_ERROR_UNSUPPORTED, "this build has no GPU runtime (OPENCAUSTICS_ENABLE_GPU)");
    return nullptr;
}
OC_API void ocRetainGpuDeposits(OCGpuDeposits) OC_NOEXCEPT {}
OC_API void ocReleaseGpuDeposits(OCGpuDeposits) OC_NOEXCEPT {}
OC_API bool ocGpuDepositsGetSlots(OCGpuDeposits, OCGpuDepositSlots*) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuDepositsCompact(OCGpuDeposits, uint32_t) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuDepositsDownload(OCGpuDeposits, OCPass, uint32_t) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuDepositsGetArrays(OCGpuDeposits, OCGpuDepositArrays*) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuDepositsClear(OCGpuDeposits) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuPhotonMapBuild(OCGpuPhotonMap, OCGpuDepositArrays const*,
                                OCRadiusDesc const*) OC_NOEXCEPT {
    return false;
}
OC_API bool ocGpuPhotonMapBuildDeposits(OCGpuPhotonMap, OCGpuDeposits,
                                        OCRadiusDesc const*) OC_NOEXCEPT {
    return false;
}
#endif

/* ------------------------------------------------------------------ passes */

OC_API OCPass ocNewPass(OCDevice d, OCPassDesc const* desc) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCPass{}, [&]() -> OCPass {
        check_cpu(d, "ocNewPass: a GPU device");
        check_desc(desc, "OCPassDesc: not initialized by ocPassDescInit");
        check(desc->kind == OC_PASS_PHOTONS || desc->kind == OC_PASS_BEAMS,
              "OCPassDesc: unknown kind");
        check(desc->capacity >= 0, "OCPassDesc: capacity < 0");
        return new OCPassImpl(d, *desc);
    });
}

OC_API void ocRetainPass(OCPass p) OC_NOEXCEPT {
    retain(p);
}
OC_API void ocReleasePass(OCPass p) OC_NOEXCEPT {
    oc::detail::release_object(p);
}

OC_API bool ocPassAppend(OCPass p, uint32_t block, void const* headers, void const* records,
                         OCPhotonTime const* times, uint32_t n) OC_NOEXCEPT {
    if (!p)
        return false;
    return guarded(p->device, false, [&] {
        if (n == 0)
            return !p->failed();
        check(headers && (records || p->desc.record_bytes == 0) && (times || !p->desc.timed),
              "ocPassAppend: null array");
        return p->append(block, headers, records, times, n);
    });
}

OC_API int64_t ocPassCount(OCPass p) OC_NOEXCEPT {
    return p ? p->count() : 0;
}
OC_API bool ocPassFailed(OCPass p) OC_NOEXCEPT {
    return p && p->failed();
}
OC_API int64_t ocPassCapacity(OCPass p) OC_NOEXCEPT {
    return p ? p->capacity : 0;
}

/* ------------------------------------------------------------- photon maps */

OC_API OCPhotonMap ocNewPhotonMap(OCDevice d) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCPhotonMap{}, [&] {
        check_cpu(d, "ocNewPhotonMap: a GPU device");
        return new OCPhotonMapImpl(d);
    });
}

OC_API void ocRetainPhotonMap(OCPhotonMap m) OC_NOEXCEPT {
    retain(m);
}
OC_API void ocReleasePhotonMap(OCPhotonMap m) OC_NOEXCEPT {
    oc::detail::release_object(m);
}

OC_API bool ocPhotonMapBuild(OCPhotonMap m, OCPass p, OCRadiusDesc const* r) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check_build(m, p, r);
        m->build(*p, *r);
        return true;
    });
}

OC_API bool ocPhotonMapRunPasses(OCPhotonMap m, OCPass p, OCRadiusDesc const* r, uint64_t count,
                                 OCPhotonRangeFunction trace, OCPhotonRangeFunction use,
                                 void* user) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check_build(m, p, r);
        check(trace && use, "ocPhotonMapRunPasses: null function");
        m->run(*p, *r, count, trace, use, user);
        return true;
    });
}

OC_API void ocPhotonMapClear(OCPhotonMap m) OC_NOEXCEPT {
    if (m)
        m->clear();
}

OC_API bool ocPhotonMapGetData(OCPhotonMap m, OCPhotonMapData* data) OC_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}

OC_API bool ocPhotonMapGetBounds(OCPhotonMap m, float lo[3], float hi[3]) OC_NOEXCEPT {
    if (!m || !lo || !hi)
        return false;
    m->bounds(lo, hi);
    return true;
}

OC_API bool ocPhotonMapGather(OCPhotonMap m, OCQuery const* q, OCKernel k, OCGatherFunction visit,
                              void* user) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(q && visit, "ocPhotonMapGather: null query or callback");
        check(k == OC_KERNEL_CONE || k == OC_KERNEL_UNIFORM, "ocPhotonMapGather: unknown kernel");
        m->gather(*q, k, visit, user);
        return true;
    });
}

/* -------------------------------------------------------------- cull masks */

OC_API OCCullMask ocNewCullMask(OCDevice d, float radius) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCCullMask{}, [&] {
        check_cpu(d, "ocNewCullMask: a GPU device");
        check(radius > 0.0f && radius < 3.40282347e38f && 0.5f / radius < 3.40282347e38f,
              "ocNewCullMask: radius not finite and > 0, or too small to invert");
        return new OCCullMaskImpl(d, radius);
    });
}

OC_API void ocRetainCullMask(OCCullMask m) OC_NOEXCEPT {
    retain(m);
}
OC_API void ocReleaseCullMask(OCCullMask m) OC_NOEXCEPT {
    oc::detail::release_object(m);
}

OC_API bool ocCullMaskClear(OCCullMask m) OC_NOEXCEPT {
    if (!m)
        return false;
    m->clear();
    return true;
}

OC_API bool ocCullMaskGetData(OCCullMask m, OCCullMaskData* data) OC_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = {m->bits.data(), m->inv_cell};
    return true;
}

OC_API bool ocCullMaskMark(OCCullMask m, float const x[3], float r) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(x != nullptr, "ocCullMaskMark: null point");
        oc::CullMaskView{m->bits.data(), m->inv_cell}.mark({x[0], x[1], x[2]}, r);
        return true;
    });
}

OC_API bool ocCullMaskKeeps(OCCullMask m, float const x[3]) OC_NOEXCEPT {
    if (!m)
        return true;
    return guarded(m->device, true, [&] {
        check(x != nullptr, "ocCullMaskKeeps: null point");
        return oc::CullMaskView{m->bits.data(), m->inv_cell}.keeps({x[0], x[1], x[2]});
    });
}

/* ------------------------------------------------------------------ guides */

OC_API OCGuide ocNewGuide(OCDevice d) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCGuide{}, [&] {
        check_cpu(d, "ocNewGuide: a GPU device");
        return new OCGuideImpl(d);
    });
}

OC_API void ocRetainGuide(OCGuide g) OC_NOEXCEPT {
    retain(g);
}
OC_API void ocReleaseGuide(OCGuide g) OC_NOEXCEPT {
    oc::detail::release_object(g);
}

OC_API bool ocGuideBuild(OCGuide g, OCGuideDesc const* desc) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->clear();
        check_desc(desc, "OCGuideDesc: not initialized by ocGuideDescInit");
        g->build(*desc);
        return true;
    });
}

OC_API bool ocGuideUpdate(OCGuide g, uint32_t pass) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(pass >= 1, "ocGuideUpdate: pass < 1");
        g->update(pass);
        return true;
    });
}

OC_API bool ocGuideReset(OCGuide g) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        g->reset();
        return true;
    });
}

OC_API bool ocGuideAddFeedback(OCGuide g, OCChannel c, void const* fixed, uint32_t n) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(c == OC_CHANNEL_SURFACE || c == OC_CHANNEL_BEAM,
              "ocGuideAddFeedback: unknown channel");
        check(fixed || n == 0, "ocGuideAddFeedback: null credits");
        g->add_feedback(c, fixed, n);
        return true;
    });
}

OC_API bool ocGuideGetData(OCGuide g, OCGuideData* data) OC_NOEXCEPT {
    if (!g || !data)
        return false;
    *data = g->data();
    return true;
}

OC_API size_t ocGuideStore(OCGuide g, void* buffer, size_t size) OC_NOEXCEPT {
    if (!g)
        return 0;
    return guarded(g->device, size_t{0}, [&] {
        check(buffer || size == 0, "ocGuideStore: null buffer");
        return g->store(buffer, size);
    });
}

OC_API bool ocGuideLoad(OCGuide g, void const* buffer, size_t size) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(buffer || size == 0, "ocGuideLoad: null buffer");
        g->load(buffer, size);
        return true;
    });
}

OC_API bool ocGuideDebugImage(OCGuide g, float* out, uint32_t* width,
                              uint32_t* height) OC_NOEXCEPT {
    if (!g)
        return false;
    return guarded(g->device, false, [&] {
        check(width && height, "ocGuideDebugImage: null size");
        g->debug_image(out, width, height);
        return true;
    });
}

/* ------------------------------------------------------------------- beams */

#if OC_ENABLE_BEAMS
OC_API OCBeamMap ocNewBeamMap(OCDevice d, OCBeamMapDesc const* desc) OC_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, OCBeamMap{}, [&] {
        check_cpu(d, "ocNewBeamMap: a GPU device");
        check_desc(desc, "OCBeamMapDesc: not initialized by ocBeamMapDescInit");
        // The time widths' arithmetic is MRS's, in int; a scene takes these three qualities.
        check(desc->np >= 1 && desc->np <= (INT_MAX - 3) / 6,
              "OCBeamMapDesc: np < 1 or > (INT_MAX - 3) / 6");
        check(desc->rtc_build_quality <= 2, // RTC_BUILD_QUALITY_HIGH
              "OCBeamMapDesc: rtc_build_quality not LOW, MEDIUM or HIGH");
        return new OCBeamMapImpl(d, *desc);
    });
}

OC_API void ocRetainBeamMap(OCBeamMap m) OC_NOEXCEPT {
    retain(m);
}
OC_API void ocReleaseBeamMap(OCBeamMap m) OC_NOEXCEPT {
    oc::detail::release_object(m);
}

OC_API bool ocBeamMapBuild(OCBeamMap m, OCPass p, float max_radius) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->clear();
        check(p != nullptr, "ocBeamMapBuild: null pass");
        check_device(m, p);
        check(p->desc.kind == OC_PASS_BEAMS, "ocBeamMapBuild: not a beam pass");
        check(max_radius > 0.0f, "ocBeamMapBuild: max_radius <= 0");
        m->build(*p, max_radius);
        return true;
    });
}

OC_API void ocBeamMapClear(OCBeamMap m) OC_NOEXCEPT {
    if (m)
        m->clear();
}

OC_API bool ocBeamMapGetData(OCBeamMap m, OCBeamMapData* data) OC_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = m->data();
    return true;
}

OC_API bool ocBeamMapGather(OCBeamMap m, OCBeamQuery const* q, OCBeamVisitFunction visit,
                            void* user) OC_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        check(q && visit, "ocBeamMapGather: null query or callback");
        m->gather(*q, visit, user);
        return true;
    });
}
#else
OC_API OCBeamMap ocNewBeamMap(OCDevice d, OCBeamMapDesc const*) OC_NOEXCEPT {
    if (d)
        d->record(OC_ERROR_UNSUPPORTED, "this build has no beams (OPENCAUSTICS_ENABLE_BEAMS)");
    return nullptr;
}
OC_API void ocRetainBeamMap(OCBeamMap) OC_NOEXCEPT {}
OC_API void ocReleaseBeamMap(OCBeamMap) OC_NOEXCEPT {}
OC_API bool ocBeamMapBuild(OCBeamMap, OCPass, float) OC_NOEXCEPT {
    return false;
}
OC_API void ocBeamMapClear(OCBeamMap) OC_NOEXCEPT {}
OC_API bool ocBeamMapGetData(OCBeamMap, OCBeamMapData*) OC_NOEXCEPT {
    return false;
}
OC_API bool ocBeamMapGather(OCBeamMap, OCBeamQuery const*, OCBeamVisitFunction, void*) OC_NOEXCEPT {
    return false;
}
#endif

#if !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif

OC_API_NAMESPACE_END
