/* Macros shared by the C ABI and the core headers. */
#pragma once

#include <opencaustics/config.h>

/* Layout of the views the core reads from runtime-built data. The host's copy is
   compiled in through ocDeviceDescInit and checked at device creation. */
#define OC_VIEW_VERSION 1

#if defined(__CUDACC__) || defined(__HIPCC__)
#define OC_HD __host__ __device__
#else
#define OC_HD
#endif

#if defined(OC_STATIC_LIB)
#define OC_API_EXPORT
#elif defined(_WIN32)
#if defined(OC_BUILDING_LIBRARY)
#define OC_API_EXPORT __declspec(dllexport)
#else
#define OC_API_EXPORT __declspec(dllimport)
#endif
#else
#define OC_API_EXPORT __attribute__((visibility("default")))
#endif

/* With OPENCAUSTICS_API_NAMESPACE the C functions have C++ linkage inside it and
   the C++ namespace is wrapped by it, so two builds can share a process; hosts
   write OC_NAMESPACE_USE once (Embree's EMBREE_API_NAMESPACE). */
#if defined(OPENCAUSTICS_API_NAMESPACE)
#if !defined(__cplusplus)
#error "a build with OPENCAUSTICS_API_NAMESPACE has a C++ ABI"
#endif
#define OC_API_NAMESPACE_BEGIN namespace OPENCAUSTICS_API_NAMESPACE {
#define OC_API_NAMESPACE_END }
#define OC_NAMESPACE_USE using namespace OPENCAUSTICS_API_NAMESPACE;
#else
#define OC_API_NAMESPACE_BEGIN
#define OC_API_NAMESPACE_END
#define OC_NAMESPACE_USE
#endif

#define OC_API OC_API_EXPORT

/* Nothing throws across the C ABI (OIDN's OIDN_NOEXCEPT). */
#if defined(__cplusplus)
#define OC_NOEXCEPT noexcept
#else
#define OC_NOEXCEPT
#endif

#define OC_NAMESPACE_BEGIN                                                                         \
    OC_API_NAMESPACE_BEGIN namespace oc {                                                          \
        inline namespace OC_VERSION_NS {
#define OC_NAMESPACE_END                                                                           \
    }                                                                                              \
    }                                                                                              \
    OC_API_NAMESPACE_END

/* On anything being retired, for one minor version; OC_DISABLE_DEPRECATED compiles
   without it (OIIO's rule). */
#if defined(__cplusplus)
#define OC_DEPRECATED(msg) [[deprecated(msg)]]
#elif defined(__GNUC__) || defined(__clang__)
#define OC_DEPRECATED(msg) __attribute__((deprecated(msg)))
#elif defined(_MSC_VER)
#define OC_DEPRECATED(msg) __declspec(deprecated(msg))
#else
#define OC_DEPRECATED(msg)
#endif
