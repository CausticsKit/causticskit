// The public headers compile after <windows.h> without NOMINMAX, which defines min, max, near
// and far as macros. Other platforms define the same macros after the standard headers they
// would break. Built without aligned new where the compiler has the flag (tests/CMakeLists.txt).
#if defined(_WIN32)
#include <windows.h>
#else
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#endif

#include <gtest/gtest.h>

#if !defined(_WIN32)
#define near
#define far
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

#include <causticskit/causticskit.hpp>

CSK_NAMESPACE_USE

TEST(Headers, CompileAfterWindowsMacros) {
    EXPECT_EQ(csk::kernel_radius(2.0f, 1.0f), 1.0f);
    EXPECT_EQ(csk::guide::quantize(0x1p33f), csk::guide::quantize(0x1p32f));
}
