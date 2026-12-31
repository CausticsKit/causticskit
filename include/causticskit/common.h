/* Macros shared by the C ABI and the core headers. */
#pragma once

#include <causticskit/config.h>

/* The layout version of the views that the core reads. cskDeviceDescInit compiles the host's
   value in, and device creation checks it. */
#define CSK_VIEW_VERSION 10

#if defined(__CUDACC__)
#define CSK_HD __host__ __device__
#else
#define CSK_HD
#endif

/* Forces the lookups and their helpers inline. A compiler may otherwise leave them out of line
   in a large host, although each call site has its own instance. */
#if defined(_MSC_VER)
#define CSK_FORCEINLINE __forceinline
#else
#define CSK_FORCEINLINE inline __attribute__((always_inline))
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

/* With CAUSTICSKIT_API_NAMESPACE, the C functions have C++ linkage inside that namespace and
   the C++ namespace is nested in it, so two builds can share a process (as Embree's
   EMBREE_API_NAMESPACE). A host writes CSK_NAMESPACE_USE once. */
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
