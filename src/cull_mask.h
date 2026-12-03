// A cull mask's bits, held against the device's budget (oc::CullMaskView).
#pragma once

#include <opencaustics/cull.h>

#include <algorithm>
#include <cstdint>

#include "object.h"

OC_API_NAMESPACE_BEGIN

struct OCCullMaskImpl : oc::detail::Object {
    // Cells of edge 2 x radius [Kern et al. 2023 sec. 3.7], all unmarked.
    OCCullMaskImpl(OCDeviceImpl* d, float radius) : Object(d), bits(d), inv_cell(0.5f / radius) {
        bits.resize(oc::detail::kCullCells / 32, "cull mask");
    }
    void clear() noexcept { std::fill(bits.begin(), bits.end(), 0u); }

    oc::detail::Buffer<uint32_t> bits;
    float const inv_cell;
};

OC_API_NAMESPACE_END
