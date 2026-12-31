// The entry points of the C ABI: validate, call the device, and turn exceptions into errors.
#include <causticskit/causticskit.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "beam_map.h"
#include "cull_mask.h"
#include "device.h"
#include "guiding.h"
#include "object.h"
#include "pass.h"
#include "photon_map.h"
#if CSK_ENABLE_GPU
#include "gpu_beam_map.h"
#include "gpu_beams.h"
#include "gpu_cull_mask.h"
#include "gpu_deposits.h"
#include "gpu_guide.h"
#include "gpu_pairs.h"
#include "gpu_photon_map.h"
#endif

CSK_API_NAMESPACE_BEGIN

namespace {

// Runs f. If f throws, records the error on `d` (unless null) for the calling thread and
// returns `fallback`.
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
[[maybe_unused]] void check_device(csk::detail::Object const* a, csk::detail::Object const* b) {
    check(a->device == b->device, "the objects belong to different devices");
}

// For a call that the object's kind of device cannot do. Checked before the arguments.
[[noreturn]] void wrong_device(char const* call) {
    throw csk::detail::Failure(CSK_ERROR_INVALID_OPERATION,
                               std::string(call) + ": not on this kind of device");
}
void gpu_only(CSKDeviceImpl const* d, char const* call) {
    if (!d->gpu)
        wrong_device(call);
}
void cpu_only(CSKDeviceImpl const* d, char const* call) {
    if (d->gpu)
        wrong_device(call);
}

template <class H> struct Gpu; // the GPU class of a handle type
#if CSK_ENABLE_GPU
template <> struct Gpu<CSKPhotonDepositsImpl> {
    using type = csk::detail::GpuPhotonDeposits;
};
template <> struct Gpu<CSKBeamDepositsImpl> {
    using type = csk::detail::GpuBeamDeposits;
};
template <> struct Gpu<CSKPhotonMapImpl> {
    using type = csk::detail::GpuPhotonMap;
};
template <> struct Gpu<CSKBeamMapImpl> {
    using type = csk::detail::GpuBeamMap;
};
template <> struct Gpu<CSKGuideImpl> {
    using type = csk::detail::GpuGuide;
};
#endif

// A GPU-only call: runs f on o as its GPU class. f is generic, so a build without the GPU never
// instantiates it, and the checks that only f calls are [[maybe_unused]].
template <class H, class F> bool on_gpu(H* o, char const* call, F&& f) {
    if (!o)
        return false;
    return guarded(o->device, false, [&] {
        gpu_only(o->device, call);
#if CSK_ENABLE_GPU
        return f(static_cast<typename Gpu<H>::type&>(*o));
#else
        (void)f;
        return false;
#endif
    });
}

// Whether a device array of floats or 32-bit words is aligned.
bool aligned(void const* a, uint32_t stride) {
    return reinterpret_cast<std::uintptr_t>(a) % 4 == 0 && stride % 4 == 0;
}

[[maybe_unused]] void check_queries(CSKGpuQueries const* q) {
    check_desc(q, "CSKGpuQueries: size < sizeof(CSKGpuQueries)");
    check(!q->count || q->x, "CSKGpuQueries: null positions");
    check(aligned(q->x, q->x_stride) && aligned(q->r, q->r_stride) &&
              aligned(q->time, q->time_stride) && (!q->x_stride || q->x_stride >= 12),
          "CSKGpuQueries: a pointer or stride not a multiple of 4, or an x_stride below 12");
}

#if CSK_ENABLE_BEAMS
// The pixel footprint of a beam map: a finite eye, and a finite angle and width >= 0.
void check_footprint(CSKPixelFootprint const& f, char const* desc) {
    if (!(std::isfinite(f.eye[0]) && std::isfinite(f.eye[1]) && std::isfinite(f.eye[2]) &&
          std::isfinite(f.angle) && f.angle >= 0.0f && std::isfinite(f.width) && f.width >= 0.0f))
        throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                   std::string(desc) + ": pixel_footprint's eye not finite, or "
                                                       "its angle or width < 0 or not finite");
}
#endif

#if CSK_ENABLE_GPU
// The acceleration structure of a GPU map, within OptiX's limits on the device.
void check_accel(CSKDeviceImpl* d, CSKGpuAccelDesc const& a, char const* desc) {
    std::string const w(desc);
    check(a.accel >= CSK_GPU_ACCEL_IAS && a.accel <= CSK_GPU_ACCEL_NONE,
          (w + ": unknown gpu.accel").c_str());
    csk::detail::Gpu const& g = *d->gpu;
    check(a.accel == CSK_GPU_ACCEL_NONE || g.desc.optix_context,
          (w + ": an acceleration structure on a device without an OptiX context").c_str());
    check(a.accel != CSK_GPU_ACCEL_IAS ||
              (a.sbt_offset <= g.max_sbt_offset &&
               (g.visibility_mask_bits >= 32 || a.visibility_mask >> g.visibility_mask_bits == 0)),
          (w + ": gpu.sbt_offset or visibility_mask past OptiX's limits").c_str());
}
#endif

#if CSK_ENABLE_GPU || CSK_ENABLE_BEAMS
void check_quality(CSKBuildQuality q, char const* desc) {
    check(static_cast<uint32_t>(q) <= CSK_BUILD_QUALITY_HIGH,
          (std::string(desc) + ": build_quality not LOW, MEDIUM or HIGH").c_str());
}
#endif

template <class T> void retain(T* o) noexcept {
    if (o)
        o->refs.fetch_add(1, std::memory_order_relaxed);
}

// Whether the cell edge of a cull mask, 2 x radius, has a finite inverse.
bool cull_radius(float radius) {
    return radius > 0.0f && radius < 3.40282347e38f && 0.5f / radius < 3.40282347e38f;
}

// The last failed device creation of the calling thread, for cskDeviceGetError(NULL), and the
// one that call returned. The message is a copy, trivially destructible like device.cpp's state.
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

// The calls on stores, shared by photon and beam deposits.

template <class H> H* new_store(CSKDeviceImpl* d, CSKDepositsDesc const* desc) {
    CSKDepositsDesc dd;
    cskDepositsDescInit(&dd);
    if (desc) {
        check_desc(desc, "CSKDepositsDesc: not initialized by cskDepositsDescInit");
        dd = *desc;
    }
    check(dd.capacity >= 0, "CSKDepositsDesc: capacity < 0");
#if CSK_ENABLE_GPU
    if (d->gpu) {
        check(dd.slots >= 1 && dd.slots <= INT_MAX &&
                  dd.capacity <= int64_t{std::numeric_limits<uint32_t>::max()},
              "CSKDepositsDesc: slots not in [1, INT_MAX], or capacity past 2^32 - 1");
        if (dd.capacity == 0)
            dd.capacity = dd.slots;
        if constexpr (std::is_same_v<H, CSKPhotonDepositsImpl>)
            return new csk::detail::GpuPhotonDeposits(d, dd);
        else
            return new csk::detail::GpuBeamDeposits(d, dd);
    }
#endif
    return new csk::detail::CpuStore<H>(d, dd);
}

template <class H, class Header>
bool append(H* s, char const* call, uint32_t block, Header const* headers, void const* records,
            CSKPhotonTime const* times, uint32_t n) {
    if (!s)
        return false;
    return guarded(s->device, false, [&] {
        cpu_only(s->device, call);
        csk::detail::Pass& p = static_cast<csk::detail::CpuStore<H>&>(*s).p;
        if (n == 0)
            return !p.failed();
        check(headers && (records || p.desc.record_bytes == 0) && (times || !p.desc.timed),
              "deposits: null array");
        return p.append(block, headers, records, times, n);
    });
}

template <class H> bool clear_store(H* s) {
    if (!s)
        return false;
    return guarded(s->device, false, [&] {
        s->clear();
        return true;
    });
}

template <class H, class Slots> bool get_slots(H* s, char const* call, Slots* slots) {
    return on_gpu(s, call, [&](auto& g) {
        if (!slots)
            return false;
        *slots = g.slots();
        return true;
    });
}

template <class H, class Arrays> bool get_arrays(H* s, char const* call, Arrays* arrays) {
    return on_gpu(s, call, [&](auto& g) {
        if (!arrays)
            return false;
        *arrays = g.arrays();
        return true;
    });
}

template <class H> bool download(H* s, char const* call, H* into, uint32_t block) {
    return on_gpu(s, call, [&](auto& g) {
        check(into && !into->device->gpu, "deposits download: into is not a CPU store");
        csk::detail::Pass& p = static_cast<csk::detail::CpuStore<H>&>(*into).p;
        check(p.desc.record_bytes == g.desc().record_bytes && p.desc.timed == g.desc().timed,
              "deposits download: into has other record_bytes or timing");
        return g.download(p, block);
    });
}

} // namespace

#if !defined(CAUSTICSKIT_API_NAMESPACE)
extern "C" {
#endif

CSK_API uint32_t cskRuntimeGetVersion(void) CSK_NOEXCEPT {
    return CSK_VERSION;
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
    retain(d);
}

CSK_API void cskReleaseDevice(CSKDevice d) CSK_NOEXCEPT {
    if (d)
        csk::detail::release(d);
}

CSK_API CSKError cskDeviceGetError(CSKDevice d, char const** message) CSK_NOEXCEPT {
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
        // The bytes the device already holds are not free, but they count against the budget.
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

CSK_API CSKDevice cskNewGpuDevice(CSKDevice parent, CSKGpuDeviceDesc const* desc) CSK_NOEXCEPT {
    CSKDeviceDesc d;
    cskDeviceDescInit(&d);
    if (parent) {
        d.error = parent->desc.error;
        d.error_user = parent->desc.error_user;
    }
    if (!desc || desc->size < sizeof(CSKGpuDeviceDesc))
        return creation_failed(&d, CSK_ERROR_INVALID_ARGUMENT,
                               "CSKGpuDeviceDesc: not initialized by cskGpuDeviceDescInit");
    if (desc->error) {
        d.error = desc->error;
        d.error_user = desc->error_user;
    }
#if CSK_ENABLE_GPU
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
    return creation_failed(&d, CSK_ERROR_UNSUPPORTED,
                           "this build has no GPU runtime (CAUSTICSKIT_ENABLE_GPU)");
#endif
}

/* ---------------------------------------------------------------- deposits */

CSK_API CSKPhotonDeposits cskNewPhotonDeposits(CSKDevice d,
                                               CSKDepositsDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKPhotonDeposits{},
                   [&] { return new_store<CSKPhotonDepositsImpl>(d, desc); });
}
CSK_API void cskRetainPhotonDeposits(CSKPhotonDeposits s) CSK_NOEXCEPT {
    retain(s);
}
CSK_API void cskReleasePhotonDeposits(CSKPhotonDeposits s) CSK_NOEXCEPT {
    csk::detail::release_object(s);
}
CSK_API CSKBeamDeposits cskNewBeamDeposits(CSKDevice d, CSKDepositsDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKBeamDeposits{}, [&] { return new_store<CSKBeamDepositsImpl>(d, desc); });
}
CSK_API void cskRetainBeamDeposits(CSKBeamDeposits s) CSK_NOEXCEPT {
    retain(s);
}
CSK_API void cskReleaseBeamDeposits(CSKBeamDeposits s) CSK_NOEXCEPT {
    csk::detail::release_object(s);
}

CSK_API bool cskPhotonDepositsAppend(CSKPhotonDeposits s, uint32_t block,
                                     CSKPhotonHeader const* headers, void const* records,
                                     CSKPhotonTime const* times, uint32_t n) CSK_NOEXCEPT {
    return append(s, "cskPhotonDepositsAppend", block, headers, records, times, n);
}
CSK_API bool cskBeamDepositsAppend(CSKBeamDeposits s, uint32_t block, CSKBeamHeader const* headers,
                                   void const* records, CSKPhotonTime const* times,
                                   uint32_t n) CSK_NOEXCEPT {
    return append(s, "cskBeamDepositsAppend", block, headers, records, times, n);
}

CSK_API bool cskPhotonDepositsClear(CSKPhotonDeposits s) CSK_NOEXCEPT {
    return clear_store(s);
}
CSK_API bool cskBeamDepositsClear(CSKBeamDeposits s) CSK_NOEXCEPT {
    return clear_store(s);
}
CSK_API int64_t cskPhotonDepositsGetCount(CSKPhotonDeposits s) CSK_NOEXCEPT {
    return s ? s->count() : 0;
}
CSK_API int64_t cskBeamDepositsGetCount(CSKBeamDeposits s) CSK_NOEXCEPT {
    return s ? s->count() : 0;
}
CSK_API int64_t cskPhotonDepositsGetCapacity(CSKPhotonDeposits s) CSK_NOEXCEPT {
    return s ? s->capacity() : 0;
}
CSK_API int64_t cskBeamDepositsGetCapacity(CSKBeamDeposits s) CSK_NOEXCEPT {
    return s ? s->capacity() : 0;
}
CSK_API bool cskPhotonDepositsHasFailed(CSKPhotonDeposits s) CSK_NOEXCEPT {
    return s && s->failed();
}
CSK_API bool cskBeamDepositsHasFailed(CSKBeamDeposits s) CSK_NOEXCEPT {
    return s && s->failed();
}

CSK_API bool cskPhotonDepositsGetSlots(CSKPhotonDeposits s, CSKGpuPhotonSlots* slots) CSK_NOEXCEPT {
    return get_slots(s, "cskPhotonDepositsGetSlots", slots);
}
CSK_API bool cskBeamDepositsGetSlots(CSKBeamDeposits s, CSKGpuBeamSlots* slots) CSK_NOEXCEPT {
    return get_slots(s, "cskBeamDepositsGetSlots", slots);
}
CSK_API bool cskPhotonDepositsCompact(CSKPhotonDeposits s, uint32_t count) CSK_NOEXCEPT {
    return on_gpu(s, "cskPhotonDepositsCompact", [&](auto& g) { return g.compact(count); });
}
CSK_API bool cskBeamDepositsCompact(CSKBeamDeposits s) CSK_NOEXCEPT {
    return on_gpu(s, "cskBeamDepositsCompact", [&](auto& g) {
        g.compact();
        return true;
    });
}
CSK_API bool cskPhotonDepositsGetArrays(CSKPhotonDeposits s,
                                        CSKGpuPhotonArrays* arrays) CSK_NOEXCEPT {
    return get_arrays(s, "cskPhotonDepositsGetArrays", arrays);
}
CSK_API bool cskBeamDepositsGetArrays(CSKBeamDeposits s, CSKGpuBeamArrays* arrays) CSK_NOEXCEPT {
    return get_arrays(s, "cskBeamDepositsGetArrays", arrays);
}
CSK_API bool cskPhotonDepositsDownload(CSKPhotonDeposits s, CSKPhotonDeposits into,
                                       uint32_t block) CSK_NOEXCEPT {
    return download(s, "cskPhotonDepositsDownload", into, block);
}
CSK_API bool cskBeamDepositsDownload(CSKBeamDeposits s, CSKBeamDeposits into,
                                     uint32_t block) CSK_NOEXCEPT {
    return download(s, "cskBeamDepositsDownload", into, block);
}

/* ------------------------------------------------------------- photon maps */

CSK_API CSKPhotonMap cskNewPhotonMap(CSKDevice d, CSKPhotonMapDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKPhotonMap{}, [&]() -> CSKPhotonMap {
        CSKPhotonMapDesc md;
        cskPhotonMapDescInit(&md);
        if (desc) {
            check_desc(desc, "CSKPhotonMapDesc: not initialized by cskPhotonMapDescInit");
            md = *desc;
        }
#if CSK_ENABLE_GPU
        if (d->gpu) {
            check_quality(md.build_quality, "CSKPhotonMapDesc");
            check_accel(d, md.gpu, "CSKPhotonMapDesc");
            return new csk::detail::GpuPhotonMap(d, md);
        }
#endif
        check(!md.knn_device || md.knn_device->gpu,
              "CSKPhotonMapDesc: knn_device is not a GPU device");
        return new csk::detail::CpuPhotonMap(d, md.knn_device);
    });
}

CSK_API void cskRetainPhotonMap(CSKPhotonMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleasePhotonMap(CSKPhotonMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskPhotonMapBuild(CSKPhotonMap m, CSKPhotonDeposits s,
                               CSKRadiusDesc const* r) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->build(s, r);
        return true;
    });
}

CSK_API bool cskPhotonMapRunPasses(CSKPhotonMap m, CSKPhotonDeposits s, CSKRadiusDesc const* r,
                                   uint64_t count, CSKRangeFunction trace, CSKRangeFunction use,
                                   void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->run(s, r, count, trace, use, user);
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

CSK_API bool cskPhotonMapBuildArrays(CSKPhotonMap m, CSKGpuPhotonArrays const* a,
                                     CSKRadiusDesc const* r) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapBuildArrays", [&](auto& gm) {
        gm.build_arrays(a, r);
        return true;
    });
}

CSK_API bool cskPhotonMapUpload(CSKPhotonMap m, CSKPhotonMap cpu) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapUpload", [&](auto& gm) {
        check(cpu && !cpu->device->gpu, "cskPhotonMapUpload: not a CPU map");
        gm.upload(static_cast<csk::detail::CpuPhotonMap const&>(*cpu));
        return true;
    });
}

CSK_API bool cskPhotonMapDownload(CSKPhotonMap m, CSKPhotonMap cpu) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapDownload", [&](auto& gm) {
        check(cpu && !cpu->device->gpu, "cskPhotonMapDownload: not a CPU map");
        gm.download(static_cast<csk::detail::CpuPhotonMap&>(*cpu));
        return true;
    });
}

CSK_API bool cskPhotonMapCopyFrom(CSKPhotonMap m, CSKPhotonMap from) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapCopyFrom", [&](auto& gm) {
        check(from && from->device->gpu, "cskPhotonMapCopyFrom: not a GPU map");
        gm.copy_from(static_cast<decltype(gm)>(*from));
        return true;
    });
}

CSK_API bool cskPhotonMapFindPairs(CSKPhotonMap m, CSKGpuQueries const* q, CSKGpuPairs p,
                                   CSKRangeFunction use, void* user) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapFindPairs", [&](auto& gm) {
        check(p != nullptr, "cskPhotonMapFindPairs: null pairs");
        check_device(&gm, p);
        check_queries(q);
        check(use != nullptr, "cskPhotonMapFindPairs: null function");
        gm.find_pairs(*q, *p, use, user);
        return true;
    });
}

CSK_API bool cskPhotonMapFindRayPairs(CSKPhotonMap m, CSKGpuRayQueries const* q, CSKGpuPairs p,
                                      CSKRangeFunction use, void* user) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapFindRayPairs", [&](auto& gm) {
        check(p != nullptr, "cskPhotonMapFindRayPairs: null pairs");
        check_device(&gm, p);
        check_desc(q, "CSKGpuRayQueries: size < sizeof(CSKGpuRayQueries)");
        check(use != nullptr, "cskPhotonMapFindRayPairs: null function");
        check(!q->count || q->queries, "CSKGpuRayQueries: null queries");
        check(aligned(q->queries, q->stride) && (!q->stride || q->stride >= sizeof(CSKRayQuery)),
              "CSKGpuRayQueries: a pointer or stride not a multiple of 4, or a stride below "
              "sizeof(CSKRayQuery)");
        gm.find_pairs(*q, *p, use, user);
        return true;
    });
}

CSK_API bool cskPhotonMapPick(CSKPhotonMap m, CSKGpuQueries const* q, CSKGpuPickDesc const* d,
                              CSKGuide g) CSK_NOEXCEPT {
    return on_gpu(m, "cskPhotonMapPick", [&](auto& gm) {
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
        CSKPhotonMapData const md = gm.data();
        uint32_t const rb = md.record_bytes;
        auto const within = [&](uint64_t offset, uint64_t bytes) {
            return offset % 4 == 0 && offset + bytes <= rb;
        };
        // The record of an empty map may have no size, and is not read.
        check(!md.count ||
                  (rb % 4 == 0 && within(d->energy.offset, 4 * uint64_t{d->energy.channels}) &&
                   (!d->credit || !g || within(d->guide_offset, 4))),
              "CSKGpuPickDesc: energy or guide cell beyond the record, or not at a multiple of 4");
        gm.pick(*q, *d, g);
        return true;
    });
}

/* --------------------------------------------------------------- gpu pairs */

#if CSK_ENABLE_GPU
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice d, uint32_t capacity) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGpuPairs{}, [&] {
        gpu_only(d, "cskNewGpuPairs");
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
#else
CSK_API CSKGpuPairs cskNewGpuPairs(CSKDevice d, uint32_t) CSK_NOEXCEPT {
    if (d)
        guarded(d, false, [&] {
            gpu_only(d, "cskNewGpuPairs");
            return true;
        });
    return nullptr;
}
CSK_API void cskRetainGpuPairs(CSKGpuPairs) CSK_NOEXCEPT {}
CSK_API void cskReleaseGpuPairs(CSKGpuPairs) CSK_NOEXCEPT {}
CSK_API bool cskGpuPairsGetData(CSKGpuPairs, CSKGpuPairsData*) CSK_NOEXCEPT {
    return false;
}
#endif

/* -------------------------------------------------------------- cull masks */

CSK_API CSKCullMask cskNewCullMask(CSKDevice d, float radius) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKCullMask{}, [&]() -> CSKCullMask {
        check(cull_radius(radius),
              "cskNewCullMask: radius not finite and > 0, or too small to invert");
#if CSK_ENABLE_GPU
        if (d->gpu)
            return new csk::detail::GpuCullMask(d, radius);
#endif
        return new csk::detail::CpuCullMask(d, radius);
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
    return guarded(m->device, false, [&] {
        m->clear();
        return true;
    });
}

CSK_API bool cskCullMaskGetData(CSKCullMask m, CSKCullMaskData* data) CSK_NOEXCEPT {
    if (!m || !data)
        return false;
    *data = {m->bits, m->inv_cell};
    return true;
}

/* ------------------------------------------------------------------ guides */

CSK_API CSKGuide cskNewGuide(CSKDevice d) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKGuide{}, [&]() -> CSKGuide {
#if CSK_ENABLE_GPU
        if (d->gpu)
            return new csk::detail::GpuGuide(d);
#endif
        return new csk::detail::CpuGuide(d);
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

CSK_API bool cskGuideGetData(CSKGuide g, CSKGuideData* data) CSK_NOEXCEPT {
    if (!g || !data)
        return false;
    *data = g->data();
    return true;
}

CSK_API bool cskGuideUpload(CSKGuide g, CSKGuide from, uint32_t parts) CSK_NOEXCEPT {
    return on_gpu(g, "cskGuideUpload", [&](auto& gg) {
        check(from && !from->device->gpu, "cskGuideUpload: from is not a CPU guide");
        check((parts &
               ~(CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK | CSK_GPU_GUIDE_VISIBILITY)) == 0,
              "cskGuideUpload: unknown parts");
        gg.upload(static_cast<csk::detail::CpuGuide const&>(*from), parts);
        return true;
    });
}

CSK_API bool cskGuideCollect(CSKGuide g, CSKGuide into, uint32_t channels) CSK_NOEXCEPT {
    return on_gpu(g, "cskGuideCollect", [&](auto& gg) {
        check(into && !into->device->gpu, "cskGuideCollect: into is not a CPU guide");
        check((channels & ~(1u << CSK_CHANNEL_SURFACE | 1u << CSK_CHANNEL_BEAM)) == 0,
              "cskGuideCollect: unknown channels");
        gg.collect(static_cast<csk::detail::CpuGuide&>(*into), channels);
        return true;
    });
}

CSK_API bool cskGuideDiscard(CSKGuide g) CSK_NOEXCEPT {
    return on_gpu(g, "cskGuideDiscard", [&](auto& gg) {
        gg.discard();
        return true;
    });
}

/* --------------------------------------------------------------- beam maps */

CSK_API CSKBeamMap cskNewBeamMap(CSKDevice d, CSKBeamMapDesc const* desc) CSK_NOEXCEPT {
    if (!d)
        return nullptr;
    return guarded(d, CSKBeamMap{}, [&]() -> CSKBeamMap {
#if CSK_ENABLE_BEAMS
        CSKBeamMapDesc md;
        cskBeamMapDescInit(&md);
        if (desc) {
            check_desc(desc, "CSKBeamMapDesc: not initialized by cskBeamMapDescInit");
            md = *desc;
        }
        check_quality(md.build_quality, "CSKBeamMapDesc");
        check_footprint(md.pixel_footprint, "CSKBeamMapDesc");
#if CSK_ENABLE_GPU
        if (d->gpu) {
            check_accel(d, md.gpu, "CSKBeamMapDesc");
            return new csk::detail::GpuBeamMap(d, md);
        }
#endif
        return new csk::detail::CpuBeamMap(d, md);
#else
        (void)desc;
        throw csk::detail::Failure(CSK_ERROR_UNSUPPORTED,
                                   "this build has no beams (CAUSTICSKIT_ENABLE_BEAMS)");
#endif
    });
}

CSK_API void cskRetainBeamMap(CSKBeamMap m) CSK_NOEXCEPT {
    retain(m);
}
CSK_API void cskReleaseBeamMap(CSKBeamMap m) CSK_NOEXCEPT {
    csk::detail::release_object(m);
}

CSK_API bool cskBeamMapBuild(CSKBeamMap m, CSKBeamDeposits s) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        m->build(s);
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
        cpu_only(m->device, "cskBeamMapGather");
        check(q && visit, "cskBeamMapGather: null query or callback");
#if CSK_ENABLE_BEAMS
        static_cast<csk::detail::CpuBeamMap const&>(*m).gather(*q, visit, user);
#else
        (void)user; // no map exists
#endif
        return true;
    });
}

CSK_API bool cskBeamMapGatherPoint(CSKBeamMap m, CSKPointQuery const* q,
                                   CSKBeamPointVisitFunction visit, void* user) CSK_NOEXCEPT {
    if (!m)
        return false;
    return guarded(m->device, false, [&] {
        cpu_only(m->device, "cskBeamMapGatherPoint");
        check(q && visit, "cskBeamMapGatherPoint: null query or callback");
#if CSK_ENABLE_BEAMS
        static_cast<csk::detail::CpuBeamMap const&>(*m).gather(*q, visit, user);
#else
        (void)user; // no map exists
#endif
        return true;
    });
}

CSK_API bool cskBeamMapBuildArrays(CSKBeamMap m, CSKGpuBeamArrays const* a) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapBuildArrays", [&](auto& gm) {
        gm.build_arrays(a);
        return true;
    });
}

CSK_API bool cskBeamMapUpload(CSKBeamMap m, CSKBeamMap cpu) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapUpload", [&](auto& gm) {
        check(cpu && !cpu->device->gpu, "cskBeamMapUpload: not a CPU map");
        gm.upload(cpu->data());
        return true;
    });
}

CSK_API bool cskBeamMapDownload(CSKBeamMap m, CSKBeamMap cpu) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapDownload", [&](auto& gm) {
        check(cpu && !cpu->device->gpu, "cskBeamMapDownload: not a CPU map");
        gm.download(static_cast<csk::detail::CpuBeamMap&>(*cpu));
        return true;
    });
}

CSK_API bool cskBeamMapCopyFrom(CSKBeamMap m, CSKBeamMap from) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapCopyFrom", [&](auto& gm) {
        check(from && from->device->gpu, "cskBeamMapCopyFrom: not a GPU map");
        gm.copy_from(static_cast<decltype(gm)>(*from));
        return true;
    });
}

CSK_API bool cskBeamMapFindPairs(CSKBeamMap m, CSKGpuBeamQueries const* q, CSKGpuPairs p,
                                 CSKRangeFunction use, void* user) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapFindPairs", [&](auto& gm) {
        check(p != nullptr, "cskBeamMapFindPairs: null pairs");
        check_device(&gm, p);
        check_desc(q, "CSKGpuBeamQueries: size < sizeof(CSKGpuBeamQueries)");
        check(use != nullptr, "cskBeamMapFindPairs: null function");
        check(!q->count || q->queries, "CSKGpuBeamQueries: null queries");
        check(aligned(q->queries, q->stride) && (!q->stride || q->stride >= sizeof(CSKBeamQuery)),
              "CSKGpuBeamQueries: a pointer or stride not a multiple of 4, or a stride below "
              "sizeof(CSKBeamQuery)");
        gm.find_pairs(*q, *p, use, user);
        return true;
    });
}

CSK_API bool cskBeamMapFindPointPairs(CSKBeamMap m, CSKGpuQueries const* q, CSKGpuPairs p,
                                      CSKRangeFunction use, void* user) CSK_NOEXCEPT {
    return on_gpu(m, "cskBeamMapFindPointPairs", [&](auto& gm) {
        check(p != nullptr, "cskBeamMapFindPointPairs: null pairs");
        check_device(&gm, p);
        check_queries(q);
        check(use != nullptr, "cskBeamMapFindPointPairs: null function");
        gm.find_pairs(*q, *p, use, user);
        return true;
    });
}

#if !defined(CAUSTICSKIT_API_NAMESPACE)
}
#endif

CSK_API_NAMESPACE_END
