// Compiles every core header for the device, in a kernel that calls the CSK_HD entry points, so
// a call to a CPU-only function in any of them fails the build. Nothing launches the kernel.
#include <causticskit/core.h>

CSK_NAMESPACE_USE
using namespace csk;

__global__ void csk_core_kernel(PhotonMapView<RgbPhoton> m, beam::Header const* beams,
                                RgbBeam const* beam_records, uint32_t n_beams, guide::GuideView g,
                                guide::FeedbackView f, CullMaskView cull,
                                optix::Photons<RgbPhoton> photons, PhotonSlots<RgbPhoton> slots,
                                float* out) {
    float s = 0.0f;

    // Lookups and kernels.
    Query q;
    q.x = Vec3f{0.5f, 0.5f, 0.5f};
    q.u = 0.3f;
    q.r = 0.1f;
    q.time = 0.5f;
    Luminance const lum{{0.2126f, 0.7152f, 0.0722f}};
    gather(m, q, Kernel::Cone, [&](uint32_t i, float w) { s += w * m[i].flux.x; });
    KList<3> list{threadIdx.x};
    gather(m, q, Kernel::Cone, list);
    list.replay([&](uint32_t i, float w) { s += w * m[i].flux.x; });
    Picked const p = pick(m, q, Kernel::Uniform, FluxLuminance<RgbPhoton>{m, lum},
                          [](uint32_t i) { return i % 2 == 0; });
    if (p)
        s += p.scale + static_cast<float>(m.host_bits(p.index));
    cull.mark(q.x, q.r);
    s += cull.keeps(q.x) ? 1.0f : 0.0f;
    PhotonTime const t{0.5f, 0.1f};
    s += time_kernel(&t, 0.45f) + kernel(Kernel::Cone, 1.0f, 0.01f, kernel_radius(0.2f, 0.1f));
    if (photons.n)
        slots.store(threadIdx.x, {q.x, q.r, 1}, photons[0], &t);

    // Beams.
    beam::Query bq;
    bq.dir = Vec3f{0.0f, 1.0f, 0.0f};
    bq.t_far = beam::cull_distance(0.5f, 0.3f);
    HgMedium const med{{0.5f, 0.5f, 0.5f}, {1.0f, 1.0f, 1.0f}, 0.3f, 0.5f};
    FixedSum<3> sum;
    for (uint32_t i = 0; i < n_beams; ++i) {
        s += beam::bounds(beams[i]).diagonal().x;
        beam::Hit h;
        if (beam::hit(beams[i], bq, h)) {
            Vec3f const c = med(beam_records[i], h, bq);
            sum.add(0, c.x);
            sum.add(1, c.y);
            sum.add(2, c.z);
        }
    }
    s += sum.value(0) + hg_phase(0.3f, bq.dir, -bq.dir);
    for (uint32_t i = 0; i < n_beams; ++i) {
        beam::PointHit h;
        if (beam::hit(beams[i], q, h))
            s += h.k * kernel(Kernel::Biweight, beam_records[i].flux.x, h.d2, h.r);
    }

    // Volume points.
    RayQuery rq;
    rq.d = Vec3f{0.0f, 0.0f, 1.0f};
    rq.r0 = 0.1f;
    rq.dr = 0.01f;
    gather_ray(
        m, rq, Kernel::Biweight, [&](uint32_t i, float t, float w) { s += w * med(m[i], t, rq).x; },
        [](uint32_t i) { return i % 2 == 0; });

    // Guiding.
    guide::Sample const gs = guide::sample(g, {0.25f, 0.5f}, {0.5f, 0.75f});
    if (gs) {
        guide::Aim const a = gs.infinite ? guide::aim_infinite(g, gs, bq.dir, {}, 10.0f)
                                         : guide::aim(g, gs, Vec3f{1.0f, 2.0f, 3.0f});
        s += a.power_scale + a.cone_spread + a.dir.x;
        guide::credit(f, guide::Channel::Surface, gs.id, s);
    }
    s += guide::ck20_prior(guide::sphere_solid_angle({}, {0.0f, 0.0f, 4.0f}, 1.0f), 2.0f, 3.0f);
    s += static_cast<float>(guide::quantize(s) & 1u);

    // MIS, radii and the walk's helpers.
    mis::Chain c = mis::receiver(0.5f, true, false);
    c = mis::through(mis::through(c));
    if (mis::lit(c, 16))
        s += mis::light_weight(c.pb, mis::pl(0.2f, 0.4f, false)) + mis::photon_weight(c.pb, 0.2f);
    s += mis::scatter(0.25f).pb;
    radius::PixelState<Vec3f> px{0.1f, 0.0f, {}};
    radius::sppm_update(px, 12u, Vec3f{1.0f, 2.0f, 3.0f}, 2.0f / 3.0f);
    radius::sppm_update(px.r, px.n, px.tau, 3u, Vec3f{1.0f, 0.0f, 0.0f}, 0.5f);
    s += px.r + radius::global(0.1f, 2.0f / 3.0f, 5u) + radius::global(0.1f, 0.5f, 5u, 3);
    s += roulette_survival(1.0f, 0.5f) + adjoint_refraction_scale(1.5f) +
         adjoint_shading_factor({0.0f, 0.0f, 1.0f}, {0.6f, 0.0f, 0.8f}, {0.0f, 0.0f, 1.0f},
                                {0.0f, 0.6f, 0.8f});

    // The math substrate.
    Frame const fr(Vec3f{0.0f, 0.0f, 1.0f});
    Vec2f const d = detail::concentric_disk_sample({0.3f, 0.7f}) * 2.0f;
    s += fr.to_world(fr.to_local({d.x, d.y, 1.0f})).x;
    detail::Bounds3f b;
    b = detail::expand(b, Vec3f{1.0f, 2.0f, 3.0f});
    s += b.diagonal().x;
    detail::StreamPick sp{0.0f, 0.5f};
    s += sp.add(0.5f) ? 1.0f : 0.0f;
    s += detail::is_finite(s) ? detail::clamp(s, 0.0f, 1.0f) : 0.0f;
    out[0] = s;
}
