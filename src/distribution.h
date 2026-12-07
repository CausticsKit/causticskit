// The build side of the core's Distribution2DView: mr-sanders math/sampling.h
// Distribution2D, over buffers the device accounts for.
#pragma once

#include <causticskit/math.h>

#include <cstddef>

#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// nv rows of nu: resize() sizes it, the caller fills func, and build() makes the cdfs,
// so a table can be rebuilt in place without allocating.
struct Distribution2D {
    explicit Distribution2D(CSKDeviceImpl* d) : func(d), cdf(d), row_int(d), marg_cdf(d) {}

    void resize(int nu_, int nv_, char const* what) {
        func.resize(static_cast<size_t>(nv_) * static_cast<size_t>(nu_), what);
        cdf.resize(static_cast<size_t>(nv_) * static_cast<size_t>(nu_ + 1), what);
        row_int.resize(static_cast<size_t>(nv_), what);
        marg_cdf.resize(static_cast<size_t>(nv_) + 1, what);
        nu = nu_;
        nv = nv_;
    }

    void build() {
        for (int v = 0; v < nv; ++v)
            build_cdf_1d(func.data() + static_cast<size_t>(v) * static_cast<size_t>(nu), nu,
                         cdf.data() + static_cast<size_t>(v) * static_cast<size_t>(nu + 1),
                         row_int[static_cast<size_t>(v)]);
        build_cdf_1d(row_int.data(), nv, marg_cdf.data(), marg_int);
    }

    Distribution2DView view() const {
        return {func.data(), cdf.data(), row_int.data(), marg_cdf.data(), marg_int, nu, nv};
    }

    Buffer<float> func, cdf, row_int, marg_cdf;
    float marg_int = 0.0f;
    int nu = 0, nv = 0;
};

} // namespace detail
CSK_NAMESPACE_END
