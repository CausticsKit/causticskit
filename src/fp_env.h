// Sets flush-to-zero and denormals-are-zero for a runtime task and restores the caller's mode
// afterwards, so the bits a build produces do not depend on which thread runs it.
#pragma once

#include <causticskit/common.h>

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#define CSK_HAS_MXCSR 1
#endif

CSK_NAMESPACE_BEGIN
namespace detail {

class FtzScope {
  public:
#if defined(CSK_HAS_MXCSR)
    FtzScope() : saved_(_mm_getcsr()) { _mm_setcsr(saved_ | 0x8040u); } // FTZ | DAZ
    ~FtzScope() { _mm_setcsr(saved_); }

  private:
    unsigned saved_;
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    FtzScope() {
        __asm__ volatile("mrs %0, fpcr" : "=r"(saved_));
        __asm__ volatile("msr fpcr, %0" : : "r"(saved_ | (uint64_t{1} << 24))); // FZ
    }
    ~FtzScope() { __asm__ volatile("msr fpcr, %0" : : "r"(saved_)); }

  private:
    uint64_t saved_;
#else
    FtzScope() = default;
#endif
    FtzScope(FtzScope const&) = delete;
    FtzScope& operator=(FtzScope const&) = delete;
};

} // namespace detail
CSK_NAMESPACE_END
