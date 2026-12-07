// A cull mask's bits, held against the device's budget (csk::CullMaskView).
#pragma once

#include <causticskit/cull.h>

#include <algorithm>
#include <cstdint>

#include "object.h"

CSK_API_NAMESPACE_BEGIN

struct CSKCullMaskImpl : csk::detail::Object {
    // Cells of edge 2 x radius [Kern et al. 2023 sec. 3.7], all unmarked.
    CSKCullMaskImpl(CSKDeviceImpl* d, float radius) : Object(d), bits(d), inv_cell(0.5f / radius) {
        bits.resize(csk::detail::kCullCells / 32, "cull mask");
    }
    void clear() noexcept { std::fill(bits.begin(), bits.end(), 0u); }

    csk::detail::Buffer<uint32_t> bits;
    float const inv_cell;
};

CSK_API_NAMESPACE_END
