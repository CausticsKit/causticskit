// Instruction-set variants of the runtime's kernels. Where the build can make one
// (cmake/CausticsKitIsa.cmake, CSK_ISA_V3) a kernel's source is compiled a second time for
// x86-64-v3, its definitions in detail::v3 beside the library's own, and a device picks by
// its CPU's level. Per source and not per function: Embree's SIMD types resolve with #if,
// so a target_clones clone would stay four lanes wide (mr-sanders core/cpu_isa.h).
#pragma once

#include <causticskit/common.h>

#if CSK_ISA_V3
#include <cpuid.h>
#endif

// Around a kernel's definitions: namespace v3 in the variant's object (CSK_ISA_NS).
#if defined(CSK_ISA_NS)
#define CSK_ISA_BEGIN namespace CSK_ISA_NS {
#define CSK_ISA_END }
#else
#define CSK_ISA_BEGIN
#define CSK_ISA_END
#endif

CSK_NAMESPACE_BEGIN
namespace detail {
namespace { // each includer's copy at its own flags: none is linked for another's

// The x86-64 psABI level the CPU and OS support, 1 to 4 (v3: AVX2, and YMM state saved), as
// glibc's get-isa-level.h counts it by CPUID and XGETBV: GCC before 12 and Clang before 18
// cannot name the levels to __builtin_cpu_supports (mr-sanders core/x86_level.h, 28ec0ec).
// 0 where the build has no variant to pick by it.
inline int isa_level() noexcept {
#if CSK_ISA_V3
    unsigned a, b, c1, d, b7 = 0, c7, c81 = 0;
    if (!__get_cpuid(1, &a, &b, &c1, &d))
        return 1;
    __get_cpuid_count(7, 0, &a, &b7, &c7, &d);
    __get_cpuid(0x80000001, &a, &b, &c81, &d);
    auto const has = [](unsigned r, unsigned bits) { return (r & bits) == bits; };
    if (!has(c1, bit_SSE3 | bit_SSSE3 | bit_CMPXCHG16B | bit_SSE4_1 | bit_SSE4_2 | bit_POPCNT) ||
        !has(c81, bit_LAHF_LM))
        return 1;
    // XCR0: the vector state the OS saves.
    unsigned xcr0 = 0;
    if (has(c1, bit_OSXSAVE))
        __asm__("xgetbv" : "=a"(xcr0) : "c"(0) : "edx");
    if (!has(c1, bit_AVX | bit_FMA | bit_F16C | bit_MOVBE) ||
        !has(b7, bit_AVX2 | bit_BMI | bit_BMI2) || !has(c81, bit_LZCNT) || !has(xcr0, 0x6))
        return 2;
    if (!has(b7, bit_AVX512F | bit_AVX512BW | bit_AVX512CD | bit_AVX512DQ | bit_AVX512VL) ||
        !has(xcr0, 0xe6))
        return 3;
    return 4;
#else
    return 0;
#endif
}

} // namespace
} // namespace detail
CSK_NAMESPACE_END
