// Instruction-set variants of the runtime's kernels. Where the build can make one
// (cmake/CausticsKitIsa.cmake, CSK_ISA_V3) a kernel's source is compiled a second time for
// x86-64-v3, its definitions in detail::v3 beside the library's own, and a device picks by
// its CPU's level. Per source and not per function: Embree's SIMD types resolve with #if,
// so a target_clones clone would stay four lanes wide (mr-sanders core/cpu_isa.h).
#pragma once

#include <causticskit/common.h>

#if CSK_ISA_V3
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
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

#if CSK_ISA_V3
#if defined(_MSC_VER) && !defined(__clang__)
// <cpuid.h>'s names for CPUID's bits [Intel SDM vol. 2A, CPUID], which MSVC has not.
enum : unsigned {
    bit_SSE3 = 1u << 0,       bit_SSSE3 = 1u << 9,     bit_FMA = 1u << 12,
    bit_CMPXCHG16B = 1u << 13, bit_SSE4_1 = 1u << 19,  bit_SSE4_2 = 1u << 20,
    bit_MOVBE = 1u << 22,     bit_POPCNT = 1u << 23,   bit_OSXSAVE = 1u << 27,
    bit_AVX = 1u << 28,       bit_F16C = 1u << 29, // leaf 1, ECX
    bit_BMI = 1u << 3,        bit_AVX2 = 1u << 5,      bit_BMI2 = 1u << 8,
    bit_AVX512F = 1u << 16,   bit_AVX512DQ = 1u << 17, bit_AVX512CD = 1u << 28,
    bit_AVX512BW = 1u << 30,  bit_AVX512VL = 1u << 31, // leaf 7, EBX
    bit_LAHF_LM = 1u << 0,    bit_LZCNT = 1u << 5,     // leaf 0x80000001, ECX
};
#endif

// A CPUID leaf's EBX and ECX, 0 past the CPU's last leaf.
struct Cpuid {
    unsigned b = 0, c = 0;
};
inline Cpuid cpuid(unsigned leaf) noexcept {
    Cpuid r;
#if defined(_MSC_VER) && !defined(__clang__)
    int v[4];
    __cpuid(v, int(leaf & 0x80000000u));
    if (unsigned(v[0]) >= leaf) {
        __cpuidex(v, int(leaf), 0);
        r = {unsigned(v[1]), unsigned(v[2])};
    }
#else
    unsigned a, d;
    __get_cpuid_count(leaf, 0, &a, &r.b, &r.c, &d);
#endif
    return r;
}
#endif

// The x86-64 psABI level the CPU and OS support, 1 to 4 (v3: AVX2, and YMM state saved), as
// glibc's get-isa-level.h counts it by CPUID and XGETBV: GCC before 12 and Clang before 18
// cannot name the levels to __builtin_cpu_supports (mr-sanders core/x86_level.h, 28ec0ec).
// 0 where the build has no variant to pick by it.
inline int isa_level() noexcept {
#if CSK_ISA_V3
    unsigned const c1 = cpuid(1).c, b7 = cpuid(7).b, c81 = cpuid(0x80000001).c;
    auto const has = [](unsigned r, unsigned bits) { return (r & bits) == bits; };
    if (!has(c1, bit_SSE3 | bit_SSSE3 | bit_CMPXCHG16B | bit_SSE4_1 | bit_SSE4_2 | bit_POPCNT) ||
        !has(c81, bit_LAHF_LM))
        return 1;
    // XCR0: the vector state the OS saves.
    unsigned xcr0 = 0;
    if (has(c1, bit_OSXSAVE)) {
#if defined(_MSC_VER) && !defined(__clang__)
        xcr0 = unsigned(_xgetbv(0));
#else
        __asm__("xgetbv" : "=a"(xcr0) : "c"(0) : "edx");
#endif
    }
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
