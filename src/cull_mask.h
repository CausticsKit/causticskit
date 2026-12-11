// A cull mask's bits, held against the device's budget (csk::CullMaskView).
#pragma once

#include <causticskit/cull.h>

#include <algorithm>
#include <cstdint>

#include "object.h"

CSK_API_NAMESPACE_BEGIN

// Cells of edge 2 x radius [Kern et al. 2023 sec. 3.7], all unmarked.
struct CSKCullMaskImpl : csk::detail::Object {
    CSKCullMaskImpl(CSKDeviceImpl* d, float radius) : Object(d), inv_cell(0.5f / radius) {}
    // Throws a Failure.
    virtual void clear() = 0;

    uint32_t* bits = nullptr; // the device's memory
    float const inv_cell;
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

struct CpuCullMask final : CSKCullMaskImpl {
    CpuCullMask(CSKDeviceImpl* d, float radius) : CSKCullMaskImpl(d, radius), words(d) {
        words.resize(kCullCells / 32, "cull mask");
        bits = words.data();
    }
    void clear() override { std::fill(words.begin(), words.end(), 0u); }

    Buffer<uint32_t> words;
};

} // namespace detail
CSK_NAMESPACE_END
