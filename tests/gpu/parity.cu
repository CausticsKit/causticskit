// test_optix_mrs.cpp's parity kernel: each core_ref.h function a device runs beside its library
// counterpart, under mr-sanders' fast math (critic G11). sample_guided_emission's is guide.cu's.
#include "programs.h"

#include <causticskit/core.h>

#include <optix.h>

extern "C" __constant__ ParityParams params;

namespace {

__device__ void put(ParityPair* o, uint32_t c, float l, float m) {
    o[c] = {__float_as_uint(l), __float_as_uint(m)};
}
__device__ void put(ParityPair* o, uint32_t c, bool l, bool m) {
    o[c] = {l, m};
}
__device__ void put(ParityPair* o, uint32_t c, uint64_t l, uint64_t m) {
    o[c] = {uint32_t(l), uint32_t(m)};
    o[c + 1] = {uint32_t(l >> 32), uint32_t(m >> 32)};
}
__device__ void put(ParityPair* o, uint32_t c, csk::Vec3f l, mrs::Vec3f m) {
    for (int j = 0; j < 3; ++j)
        put(o, c + j, l[j], m[j]);
}
__device__ mrs::Vec3f M(csk::Vec3f v) {
    return {v.x, v.y, v.z};
}

} // namespace

extern "C" __global__ void __raygen__parity() {
    uint32_t const i = optixGetLaunchIndex().x;
    ParityInput const in = params.in[i];
    ParityPair* const o = params.out + std::size_t{i} * kChecks;

    put(o, kLightWeight, csk::mis::light_weight(in.pb, in.pl),
        mrs::caustic_light_weight(in.pb, in.pl));
    put(o, kPhotonWeight, csk::mis::photon_weight(in.pb, in.pl),
        mrs::caustic_photon_weight(in.pb, in.pl));
    put(o, kPl, csk::mis::pl(in.pb, in.pl, in.delta), mrs::caustic_pl(in.pb, in.pl, in.delta));
    mrs::PhotonTime const t{in.time.t, in.time.h};
    put(o, kTimeKernel, csk::time_kernel(&in.time, in.u), mrs::time_kernel(&t, in.u));
    put(o, kQuantize, csk::guide::quantize(in.w), mrs::quantize_visibility(in.w));
    put(o, kRoulette,
        csk::roulette_survival(csk::max_component(in.before), csk::max_component(in.after)),
        mrs::roulette_q(M(in.before), M(in.after)));
    put(o, kAdjoint, in.f * csk::adjoint_refraction_scale(in.eta),
        mrs::adjoint_f_over_pdf(M(in.f), in.eta));

    // test_core.cpp's Beam.HgMediumAndCullMatchMrs, composed as mr-sanders' beams are to be
    // (plan-m3 GW4): beam::hit, beam_estimate's medium term on its Hit, then beam_seen after the
    // branch. Not HgMedium: in one block, OptiX reassociates its flux x scale under fast math.
    csk::beam::Hit h{};
    bool const hit = csk::beam::hit(in.beam, in.q, h);
    mrs::PhotonBeam const mb{
        M(in.beam.p0),  M(in.beam.p1),     {in.rec.flux.x, in.rec.flux.y, in.rec.flux.z},
        in.beam.radius, M(in.rec.sigma_t), 1.0f};
    mrs::BeamTerm composed;
    if (hit) {
        float const hg = mrs::HGPhase{in.med.g}.eval(-M(h.dir), -M(in.q.dir));
        auto const leg = [&](float sb, float sq) {
            return std::exp(-sb * h.s - (sq - in.med.sigma_cull) * h.d_cam);
        };
        mrs::Vec3f const Tr{leg(in.rec.sigma_t.x, in.med.sigma_t.x),
                            leg(in.rec.sigma_t.y, in.med.sigma_t.y),
                            leg(in.rec.sigma_t.z, in.med.sigma_t.z)};
        composed.scale = M(in.med.sigma_s) * Tr * (hg * h.k / h.sin_theta);
    }
    mrs::BeamQuery mq;
    mq.origin = M(in.q.origin);
    mq.dir = M(in.q.dir);
    mq.t_near = in.q.t_near;
    mq.t_far = in.q.t_far;
    mq.sigma_s = M(in.med.sigma_s);
    mq.sigma_t = M(in.med.sigma_t);
    mq.sigma_cull = in.med.sigma_cull;
    mq.g = in.med.g;
    mq.u_width = in.q.u_width;
    mq.w_pixel = in.q.w_pixel;
    mrs::BeamTerm const term = mrs::beam_estimate(mb, mq, nullptr);
    mrs::Color3f const lib = mrs::beam_seen(mb, composed), seen = mrs::beam_seen(mb, term);
    put(o, kBeamHit, hit, term.mis > 0.0f);
    put(o, kBeamSeen, csk::Vec3f{lib.r, lib.g, lib.b}, {seen.r, seen.g, seen.b});
    put(o, kCullEnd, in.q.t_near + csk::beam::cull_distance(in.sigma, in.u_cull),
        mrs::beam_cull_end(in.q.t_near, in.sigma, in.u_cull));
    csk::FixedSum<3> s;
    for (int c = 0; c < 3; ++c)
        s.add(c, in.rec.flux[c] * in.w);
    mrs::BeamSum m;
    m.add(mb.flux, in.w);
    for (int c = 0; c < 3; ++c)
        put(o, kBeamSum + 2 * c, s.fx[c], m.fx[c]);
}
