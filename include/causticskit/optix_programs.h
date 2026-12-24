// OptiX program bodies for lookups in a GPU photon map (optix::Photons). A host's own raygen,
// intersection and any-hit programs call them, one line each. Device code only, compiled by
// the host against its OptiX headers (7.0 or later).
//
// A lookup is a ray of length FLT_MIN at the query point [Eva21; Kern23 3.6]. Each photon whose
// kernel holds the point reports a hit, and the any-hit program ignores it so that traversal goes
// on. Only an any-hit is promised one call per primitive, with
// OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL on the GAS, so the visit is in the any-hit.
// The pipeline needs custom primitives, one attribute word (two for photon_intersection_seen),
// the payload words given below, a miss program (it may be empty) and a trace depth of 2 if a
// closest-hit program looks up. Launch params that hold a Photons are declared extern
// __constant__, or defined with every member initialised: CUDA refuses dynamic initialisation.
#pragma once

#include <causticskit/gpu.h>

#include <cfloat>
#include <cstdint>
#include <optix_device.h>
#include <type_traits>

CSK_NAMESPACE_BEGIN
namespace optix {

// The SBT offset and stride, miss index and visibility mask of a lookup ray, as optixTrace
// takes them. OptiX adds the instance's SBT offset, so with an instance offset of 0,
// sbt_offset is the index of the lookup's hit group.
struct Trace {
    uint32_t sbt_offset = 0, sbt_stride = 1, miss = 0, mask = 0xFF;
};

namespace detail {

// The lookup ray: from x along +z over [0, FLT_MIN], at time 0, with no flags.
template <class... Payload>
__forceinline__ __device__ void trace(uint64_t handle, Vec3f x, Trace t, Payload&... p) {
    optixTrace(handle, {x.x, x.y, x.z}, {0.0f, 0.0f, 1.0f}, 0.0f, FLT_MIN, 0.0f,
               OptixVisibilityMask(t.mask), OPTIX_RAY_FLAG_NONE, t.sbt_offset, t.sbt_stride, t.miss,
               p...);
}

// The same ray with a pointer to the caller's stack in its last two payload words, low word
// first (as pbrt-v4 packPointer).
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

// The host data of a pick, as its intersection program reads it (see pick below).
template <class H> __forceinline__ __device__ decltype(auto) host() {
    if constexpr (std::is_same_v<H, uint32_t>)
        return optixGetPayload_5();
    else
        return *pointer<H const>(optixGetPayload_5(), optixGetPayload_6());
}

// The intersection program of both lookups. It reports photon i at tmax, with kernel x
// weight(record) x time kernel as attribute 0, if that is finite and > 0, as csk::pick weighs
// i. The record is loaded with the header, before the radius test, so that both loads are
// issued together. M is a Photons<R>, or any map with n, handle, times, header(i) and [i].
// With Seen (a pick with seen, csk::pick), every accepted photon within its own radius
// reports: attribute 0 is its weight at the clipped radius, or 0 beyond that radius, and
// attribute 1 is its weight at its own radius.
template <bool Seen = false, class M, class W, class A>
__forceinline__ __device__ void report(M const& m, Kernel k, float qr, float qt, W const& weight,
                                       A const& accept) {
    uint32_t const i = optixGetPrimitiveIndex();
    float3 const o = optixGetObjectRayOrigin();
    auto const record = m[i];
    float const own = m.header(i).radius, r = kernel_radius(own, qr);
    float const d2 = length_squared(m.header(i).pos - Vec3f{o.x, o.y, o.z});
    if (!(d2 < (Seen ? own * own : r * r)) || !accept(i))
        return;
    float const hw = weight(record);
    float const t = time_kernel(m.times ? m.times + i : nullptr, qt);
    float const w = Seen && !(d2 < r * r) ? 0.0f : kernel(k, hw, d2, r) * t;
    if constexpr (Seen)
        optixReportIntersection(
            optixGetRayTmax(), 0, __float_as_uint(w),
            __float_as_uint((csk::detail::max)(0.0f, kernel(k, hw, d2, own) * t)));
    else if (w > 0.0f && csk::detail::is_finite(w))
        optixReportIntersection(optixGetRayTmax(), 0, __float_as_uint(w));
}

// What the payload of a gather points to. The query comes first, so the intersection program
// reads it without knowing V.
template <class V> struct Gathering {
    Query q;
    V* visit;
};
static_assert(std::is_standard_layout_v<Query>, "pointer-interconvertible with a Gathering");

} // namespace detail

// Picks one photon in proportion to kernel x weight x time kernel, as csk::pick, and returns
// {index, sum / weight(m[index], host)}. Payload words 0-4 hold the pick's sum, uniform and
// index, q.r and q.time. `host` is the data of type H that the weight and the intersection
// program's accept read. The default H, uint32_t (e.g. a hero channel), travels in word 5: 6
// payload words. Any other H is named explicitly (pick<Shading>), e.g. a hero channel and a
// query normal for a face-normal test [Kern23 3.6]. It stays on the caller's stack and words
// 5-6 hold its address: 7 payload words. An empty map or a non-finite q.x traces nothing. M
// is as for report.
template <class H = uint32_t, class M, class W>
__forceinline__ __device__ Picked pick(M const& m, Query const& q,
                                       csk::detail::identity_t<H> const& host, W const& weight,
                                       Trace t = {}) {
    if (m.n == 0 || !csk::detail::finite(q.x)) // OptiX defines no ray from such an origin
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

// The intersection program of pick, for the same H. It calls weight(m[i], H const&) and
// accept(uint32_t, H const&). M is as for report.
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
// radius. The pipeline needs two attribute words.
template <class H = uint32_t, class M, class W, class A = AcceptAll>
__forceinline__ __device__ void photon_intersection_seen(M const& m, Kernel k, W const& weight,
                                                         A const& accept = {}) {
    decltype(auto) h = detail::host<H>();
    detail::report<true>(
        m, k, __uint_as_float(optixGetPayload_3()), __uint_as_float(optixGetPayload_4()),
        [&](auto const& record) { return weight(record, h); },
        [&](uint32_t i) { return accept(i, h); });
}

// The any-hit program of pick. With a `seen`, it first calls seen(i, weight at the photon's
// own radius, host data).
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

// Visits every photon within its kernel radius of q.x, as csk::gather. The any-hit program
// calls visit(i, kernel x time kernel) in an order that OptiX does not specify, so a visitor
// should sum independently of the order (FixedSum) or be unbiased in any order (KList).
// Payload words 0-1 point to q and visit on the caller's stack. An empty map or a non-finite
// q.x traces nothing. M is as for report.
template <class M, class V>
__forceinline__ __device__ void gather(M const& m, Query const& q, V& visit, Trace t = {}) {
    if (m.n == 0 || !csk::detail::finite(q.x))
        return;
    detail::Gathering<V> const g{q, &visit};
    detail::trace_pointer(m.handle, q.x, t, &g);
}

// The intersection program of gather. accept(i) is as for csk::gather.
template <class M, class A = AcceptAll>
__forceinline__ __device__ void gather_intersection(M const& m, Kernel k, A const& accept = {}) {
    Query const& q = *detail::pointer<Query const>(optixGetPayload_0(), optixGetPayload_1());
    detail::report(m, k, q.r, q.time, [](auto const&) { return 1.0f; }, accept);
}

// The any-hit program of gather, for the same V.
template <class V> __forceinline__ __device__ void gather_anyhit() {
    detail::Gathering<V> const& g =
        *detail::pointer<detail::Gathering<V> const>(optixGetPayload_0(), optixGetPayload_1());
    (*g.visit)(optixGetPrimitiveIndex(), __uint_as_float(optixGetAttribute_0()));
    optixIgnoreIntersection();
}

// The primitive p that a beam map's intersection program runs on, for BeamMapView::hit.
template <class R> __forceinline__ __device__ uint32_t beam_primitive(BeamMapView<R> const& m) {
    return m.instanced ? optixGetInstanceIndex() : optixGetPrimitiveIndex();
}

// The FixedSum<3> of a beam gather in payload words 0-5: two words per channel, low word
// first. A host's beam programs keep their own traversal and sum with these.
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
