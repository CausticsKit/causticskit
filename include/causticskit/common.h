/* Macros shared by the C ABI and the core headers. */
#pragma once

#include <causticskit/config.h>

/* Layout of the views the core reads from runtime-built data. The host's copy is
   compiled in through cskDeviceDescInit and checked at device creation. */
#define CSK_VIEW_VERSION 5

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CSK_HD __host__ __device__
#else
#define CSK_HD
#endif

#if defined(CSK_STATIC_LIB)
#define CSK_API_EXPORT
#elif defined(_WIN32)
#if defined(CSK_BUILDING_LIBRARY)
#define CSK_API_EXPORT __declspec(dllexport)
#else
#define CSK_API_EXPORT __declspec(dllimport)
#endif
#else
#define CSK_API_EXPORT __attribute__((visibility("default")))
#endif

/* With CAUSTICSKIT_API_NAMESPACE the C functions have C++ linkage inside it and
   the C++ namespace is wrapped by it, so two builds can share a process; hosts
   write CSK_NAMESPACE_USE once (Embree's EMBREE_API_NAMESPACE). */
#if defined(CAUSTICSKIT_API_NAMESPACE)
#if !defined(__cplusplus)
#error "a build with CAUSTICSKIT_API_NAMESPACE has a C++ ABI"
#endif
#define CSK_API_NAMESPACE_BEGIN namespace CAUSTICSKIT_API_NAMESPACE {
#define CSK_API_NAMESPACE_END }
#define CSK_NAMESPACE_USE using namespace CAUSTICSKIT_API_NAMESPACE;
#else
#define CSK_API_NAMESPACE_BEGIN
#define CSK_API_NAMESPACE_END
#define CSK_NAMESPACE_USE
#endif

#define CSK_API CSK_API_EXPORT

/* Nothing throws across the C ABI (OIDN's OIDN_NOEXCEPT). */
#if defined(__cplusplus)
#define CSK_NOEXCEPT noexcept
#else
#define CSK_NOEXCEPT
#endif

#define CSK_NAMESPACE_BEGIN                                                                        \
    CSK_API_NAMESPACE_BEGIN namespace csk {                                                        \
        inline namespace CSK_VERSION_NS {
#define CSK_NAMESPACE_END                                                                          \
    }                                                                                              \
    }                                                                                              \
    CSK_API_NAMESPACE_END

/* On anything being retired, for one minor version; CSK_DISABLE_DEPRECATED compiles
   without it (OIIO's rule). */
#if defined(__cplusplus)
#define CSK_DEPRECATED(msg) [[deprecated(msg)]]
#elif defined(__GNUC__) || defined(__clang__)
#define CSK_DEPRECATED(msg) __attribute__((deprecated(msg)))
#elif defined(_MSC_VER)
#define CSK_DEPRECATED(msg) __declspec(deprecated(msg))
#else
#define CSK_DEPRECATED(msg)
#endif
