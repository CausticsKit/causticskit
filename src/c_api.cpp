// The C ABI's entry points: validate, call the device, and turn exceptions into errors.
#include <climits>
#include <cstring>
#include <new>
#include <utility>

#include "device.h"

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

// The calling thread's last failed ocNewDevice, for ocGetDeviceError(NULL).
struct CreationError {
    OCError code = OC_ERROR_NONE;
    char const* message = "";
};
thread_local CreationError t_creation;

OCDevice creation_failed(OCDeviceDesc const* desc, OCError code, char const* message) {
    t_creation = {code, message};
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
    if (desc->memory_budget < 0 || desc->threads > static_cast<uint32_t>(INT_MAX))
        return creation_failed(desc, OC_ERROR_INVALID_ARGUMENT,
                               "OCDeviceDesc: memory_budget < 0 or threads > INT_MAX");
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
    if (d && d->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete d;
}

OC_API OCError ocGetDeviceError(OCDevice d, char const** message) OC_NOEXCEPT {
    if (!d) {
        CreationError const e = std::exchange(t_creation, CreationError{});
        if (message)
            *message = e.message;
        return e.code;
    }
    return d->take_error(message);
}

OC_API bool ocDeviceSupports(OCDevice d, char const* feature) OC_NOEXCEPT {
    if (!d || !feature)
        return false;
    if (std::strcmp(feature, "beams") == 0)
        return OC_ENABLE_BEAMS != 0;
    if (std::strcmp(feature, "tbb") == 0)
        return OC_TASKING_TBB != 0;
    return false;
}

OC_API bool ocDeviceGetStat(OCDevice d, char const* name, double* value) OC_NOEXCEPT {
    if (!d || !name || !value)
        return false;
    return guarded(d, false, [&] { return d->stat(name, *value); });
}

#if !defined(OPENCAUSTICS_API_NAMESPACE)
}
#endif

OC_API_NAMESPACE_END
