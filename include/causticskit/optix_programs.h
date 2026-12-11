// OptiX program bodies for lookups in a GPU photon map (optix::Photons): a host's own raygen,
// intersection and any-hit programs call them, one line each (PLAN.md 6). Device code only,
// compiled by the host's nvcc or clang CUDA against its OptiX headers (7.0 or later).
//
// A lookup is a ray of length FLT_MIN at the query point, which each photon whose kernel holds
// it reports (Evangelou et al. 2021's inverse radius search, as Kern et al. 2023 sec. 3.6 and
// mr-sanders shade.cu:349-391 collect photons). Its any-hit ignores every hit, so tmax never
// shrinks and traversal visits every box that holds the point. Only an any-hit is promised one
// call a primitive, so the GAS needs OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL. The
// pipeline needs custom primitives, one attribute word, the payload words below, a miss
// program, which may be empty, and a trace depth of 2 where a closest-hit looks up. Launch
// params that hold a Photons are declared extern __constant__, as the OptiX Programming Guide
// (sec. 6.6) and mr-sanders (shade.cu:38) declare them; a definition initializes every
// member, or Photons' initializers make its initialization dynamic, which CUDA refuses.
#pragma once

#include <causticskit/gpu.h>

#include <cfloat>
#include <cstdint>
#include <optix_device.h>
#include <type_traits>

CSK_NAMESPACE_BEGIN
namespace optix {

// A lookup ray's SBT offset and stride, miss index and visibility mask, as optixTrace takes
// them. OptiX adds the instance's SBT offset to the ray's, so under an instance whose offset
// is 0, sbt_offset names the lookup's hit group.
struct Trace {
    uint32_t sbt_offset = 0, sbt_stride = 1, miss = 0, mask = 0xFF;
};

namespace detail {

// The lookup ray: from x along +z over [0, FLT_MIN], at time 0, with no flags
// (mr-sanders shade.cu:353-355).
template <class... Payload>
__forceinline__ __device__ void trace(uint64_t handle, Vec3f x, Trace t, Payload&... p) {
    optixTrace(handle, {x.x, x.y, x.z}, {0.0f, 0.0f, 1.0f}, 0.0f, FLT_MIN, 0.0f,
               OptixVisibilityMask(t.mask), OPTIX_RAY_FLAG_NONE, t.sbt_offset, t.sbt_stride, t.miss,
               p...);
}

// The same ray with a pointer to the caller's stack in its last two payload words, low word
// first (pbrt-v4's packPointer; mr-sanders march.cu's BeamGather).
template <class T, class... Payload>
__forceinline__ __device__ void trace_pointer(uint64_t handle, Vec3f x, Trace t, T const* data,
                                              Payload&... p) {
    uint64_t const a = reinterpret_cast<uint64_t>(data);
    uint32_t lo = uint32_t(a), hi = uint32_t(a >> 32);
    trace(handle, x, t, p..., lo, hi);
}
template <class T> __forceinline__ __device__ T* pointer(uint32_t lo, uint32_t hi) {
    return reinterpret_cast<T*>(uint64_t(lo) | uint64_t(hi) << 32);
}

// A pick's host data, as its intersection program reads it (pick, below).
template <class H> __forceinline__ __device__ decltype(auto) host() {
    if constexpr (std::is_same_v<H, uint32_t>)
        return optixGetPayload_5();
    else
        return *pointer<H const>(optixGetPayload_5(), optixGetPayload_6());
}

// Both lookups' intersection program: photon i's kernel x weight(its record) x time kernel at
// the ray's object-space origin, reported at tmax as attribute 0 if positive and finite, as
// csk::pick's walk weighs i (photon.h). Its record is loaded with its node, so that both loads
// are issued before the radius test (driver 615.78 keeps that order; nothing forces it), and
// weighed only inside its kernel radius (PLAN.md Q17; M3's ablation). M is a Photons<R>, or
// any map with its n, handle, times, node(i) and [i].
template <class M, class W, class A>
__forceinline__ __device__ void report(M const& m, Kernel k, float qr, float qt, W const& weight,
                                       A const& accept) {
    uint32_t const i = optixGetPrimitiveIndex();
    float3 const o = optixGetObjectRayOrigin();
    auto const record = m[i];
    float const r = kernel_radius(m.node(i).radius, qr);
    float const d2 = length_squared(m.node(i).pos - Vec3f{o.x, o.y, o.z});
    if (!(d2 < r * r) || !accept(i))
        return;
    float const w =
        kernel(k, weight(record), d2, r) * time_kernel(m.times ? m.times + i : nullptr, qt);
    if (w > 0.0f && csk::detail::is_finite(w))
        optixReportIntersection(optixGetRayTmax(), 0, __float_as_uint(w));
}

// report's for a pick with seen (csk::pick): photon i within its own radius reports, accept
// taking it, its weight at the clipped radius as attribute 0, 0 beyond it, and at its own
// radius as attribute 1. The any-hit program tests what it adds, as csk::pick does.
template <class M, class W, class A>
__forceinline__ __device__ void report_seen(M const& m, Kernel k, float qr, float qt,
                                            W const& weight, A const& accept) {
    uint32_t const i = optixGetPrimitiveIndex();
    float3 const o = optixGetObjectRayOrigin();
    auto const record = m[i];
    float const own = m.node(i).radius, r = kernel_radius(own, qr);
    float const d2 = length_squared(m.node(i).pos - Vec3f{o.x, o.y, o.z});
    if (!(d2 < own * own) || !accept(i))
        return;
    float const hw = weight(record);
    float const t = time_kernel(m.times ? m.times + i : nullptr, qt);
    float const w = d2 < r * r ? kernel(k, hw, d2, r) * t : 0.0f;
    optixReportIntersection(optixGetRayTmax(), 0, __float_as_uint(w),
                            __float_as_uint(kernel(k, hw, d2, own) * t));
}

// What a gather's payload points to. The query comes first, so its intersection program
// reads it without knowing V.
template <class V> struct Gathering {
    Query q;
    V* visit;
};
static_assert(std::is_standard_layout_v<Query>, "pointer-interconvertible with a Gathering");

} // namespace detail

// One photon chosen in proportion to kernel x weight x time kernel, as csk::pick, and its
// scale: {index, sum / weight(m[index], host)} (mr-sanders photon_picked,
// photon_tree.h:103-117). Payload words 0-4 are the pick's sum, uniform and index, q.r and
// q.time (mr-sanders' order, shade.cu:351-355). `host` is what the weight and the
// intersection program's accept read, an H, as photon_intersection<H> names it. The default,
// uint32_t, e.g. mr-sanders' hero channel, rides word 5, for 6 words in all. H is not
// deduced, so an int hero converts to the word. Any other H, e.g. a hero channel and a query
// normal for a face-normal test (Kern et al. 2023 sec. 3.6), is named (pick<Shading>), stays
// on the caller's stack and words 5-6 hold its address, for 7. A map with n = 0 traces
// nothing. M as report's.
template <class H = uint32_t, class M, class W>
__forceinline__ __device__ Picked pick(M const& m, Query const& q,
                                       csk::detail::identity_t<H> const& host, W const& weight,
                                       Trace t = {}) {
    if (m.n == 0)
        return {};
    uint32_t sum = __float_as_uint(0.0f), u = __float_as_uint(q.u), k = kNone,
             r = __float_as_uint(q.r), time = __float_as_uint(q.time);
    if constexpr (std::is_same_v<H, uint32_t>) {
        uint32_t h = host;
        detail::trace(m.handle, q.x, t, sum, u, k, r, time, h);
    } else {
        detail::trace_pointer(m.handle, q.x, t, &host, sum, u, k, r, time);
    }
    if (k == kNone)
        return {};
    float const s = __uint_as_float(sum) / weight(m[k], host);
    return csk::detail::is_finite(s) ? Picked{k, s} : Picked{};
}

// pick's intersection program, for its H: weight(m[i], H const&) and accept(uint32_t, H const&)
// (mr-sanders __intersection__photon, shade.cu:370-380). M as report's.
template <class H = uint32_t, class M, class W, class A = AcceptAll>
__forceinline__ __device__ void photon_intersection(M const& m, Kernel k, W const& weight,
                                                    A const& accept = {}) {
    decltype(auto) h = detail::host<H>();
    detail::report(
        m, k, __uint_as_float(optixGetPayload_3()), __uint_as_float(optixGetPayload_4()),
        [&](auto const& record) { return weight(record, h); },
        [&](uint32_t i) { return accept(i, h); });
}

// The intersection program of a pick with seen (csk::pick), which reaches each photon's own
// radius; the pipeline takes two attribute words, OptiX's minimum.
template <class H = uint32_t, class M, class W, class A = AcceptAll>
__forceinline__ __device__ void photon_intersection_seen(M const& m, Kernel k, W const& weight,
                                                         A const& accept = {}) {
    decltype(auto) h = detail::host<H>();
    detail::report_seen(
        m, k, __uint_as_float(optixGetPayload_3()), __uint_as_float(optixGetPayload_4()),
        [&](auto const& record) { return weight(record, h); },
        [&](uint32_t i) { return accept(i, h); });
}

// pick's any-hit program (mr-sanders __anyhit__photon, shade.cu:384-391); with seen, that of a
// pick with seen, which calls seen(i, weight at the own radius, host data) first.
template <class H = uint32_t, class S = SeeNone>
__forceinline__ __device__ void photon_anyhit(S const& seen = {}) {
    uint32_t const i = optixGetPrimitiveIndex();
    float const w = __uint_as_float(optixGetAttribute_0());
    if constexpr (!std::is_same_v<S, SeeNone>)
        seen(i, __uint_as_float(optixGetAttribute_1()), detail::host<H>());
    csk::detail::StreamPick pick{__uint_as_float(optixGetPayload_0()),
                                 __uint_as_float(optixGetPayload_1())};
    if (csk::detail::is_finite(w) && pick.add(w))
        optixSetPayload_2(i);
    optixSetPayload_0(__float_as_uint(pick.sum));
    optixSetPayload_1(__float_as_uint(pick.u));
    optixIgnoreIntersection();
}

// Every photon within its kernel radius of q.x, as csk::gather: the any-hit program calls
// visit(i, kernel x time kernel) in an order OptiX does not specify, so a visitor sums order-
// independently (FixedSum) or is unbiased in any order (KList). Payload words 0-1 point to q and
// visit on the caller's stack (Kern et al. 2023 sec. 3.6). A map with n = 0 traces nothing.
// M as report's.
template <class M, class V>
__forceinline__ __device__ void gather(M const& m, Query const& q, V& visit, Trace t = {}) {
    if (m.n == 0)
        return;
    detail::Gathering<V> const g{q, &visit};
    detail::trace_pointer(m.handle, q.x, t, &g);
}

// gather's intersection program; accept(i) as csk::gather's.
template <class M, class A = AcceptAll>
__forceinline__ __device__ void gather_intersection(M const& m, Kernel k, A const& accept = {}) {
    Query const& q = *detail::pointer<Query const>(optixGetPayload_0(), optixGetPayload_1());
    detail::report(m, k, q.r, q.time, [](auto const&) { return 1.0f; }, accept);
}

// gather's any-hit program, for its V.
template <class V> __forceinline__ __device__ void gather_anyhit() {
    detail::Gathering<V> const& g =
        *detail::pointer<detail::Gathering<V> const>(optixGetPayload_0(), optixGetPayload_1());
    (*g.visit)(optixGetPrimitiveIndex(), __uint_as_float(optixGetAttribute_0()));
    optixIgnoreIntersection();
}

// A beam gather's FixedSum<3> in payload words 0-5, two a channel, low word first
// (mr-sanders beam_payload and intersect_beam, trace.cu:751-758, 790-797). A host's beam
// programs keep their own traversal (PLAN.md 6) and sum with these.
__forceinline__ __device__ FixedSum<3> fixed_sum_payload() {
    FixedSum<3> s;
    s.fx[0] = uint64_t(optixGetPayload_0()) | uint64_t(optixGetPayload_1()) << 32;
    s.fx[1] = uint64_t(optixGetPayload_2()) | uint64_t(optixGetPayload_3()) << 32;
    s.fx[2] = uint64_t(optixGetPayload_4()) | uint64_t(optixGetPayload_5()) << 32;
    return s;
}
__forceinline__ __device__ void set_fixed_sum_payload(FixedSum<3> const& s) {
    optixSetPayload_0(unsigned(s.fx[0]));
    optixSetPayload_1(unsigned(s.fx[0] >> 32));
    optixSetPayload_2(unsigned(s.fx[1]));
    optixSetPayload_3(unsigned(s.fx[1] >> 32));
    optixSetPayload_4(unsigned(s.fx[2]));
    optixSetPayload_5(unsigned(s.fx[2] >> 32));
}

} // namespace optix
CSK_NAMESPACE_END
