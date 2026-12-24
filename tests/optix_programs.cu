// Every csk::optix body called from entry programs, as in a host's module, so a body that stops
// compiling for the device fails the build. Built with nvcc or clang CUDA (csk_optix_programs)
// and to OptiX-IR (csk_optix_programs_ir). Compile only.
#include <causticskit/optix_programs.h>

CSK_NAMESPACE_USE
using namespace csk;

namespace {

// A pick weight: the luminance seen by a camera path with hero channel `word` (-1: all channels).
struct SeenLuminance {
    Luminance lum;
    CSK_HD float operator()(RgbPhoton const& p, uint32_t word) const {
        int32_t const hero = static_cast<int32_t>(word);
        if (hero < 0)
            return lum(p.flux);
        return lum({hero == 0 ? p.flux.x : 0.0f, hero == 1 ? p.flux.y : 0.0f,
                    hero == 2 ? p.flux.z : 0.0f});
    }
    // Any other host type fails the build: pick must convert a host value to its H (uint32_t by
    // default), not deduce H, e.g. take an int and send it by pointer.
    template <class T> CSK_HD float operator()(RgbPhoton const&, T const&) const = delete;
};

// Host data larger than one word: a hero channel and the normal of the query, for a face-normal
// test (Kern et al. 2023 sec. 3.6) on the incident direction of the photon.
struct Shading {
    uint32_t hero;
    Vec3f n;
};
struct ShadedLuminance {
    Luminance lum;
    CSK_HD float operator()(RgbPhoton const& p, Shading const& s) const {
        return SeenLuminance{lum}(p, s.hero);
    }
};
struct FacesNormal {
    optix::Photons<RgbPhoton> m;
    CSK_HD bool operator()(uint32_t i, Shading const& s) const { return dot(m[i].dir, s.n) > 0.0f; }
};

// An order-independent gather (FixedSum).
struct FluxSum {
    optix::Photons<RgbPhoton> m;
    FixedSum<3> sum;
    CSK_HD void operator()(uint32_t i, float w) {
        sum.add(0, m[i].flux.x * w);
        sum.add(1, m[i].flux.y * w);
        sum.add(2, m[i].flux.z * w);
    }
};

} // namespace

// Every member is initialised, so the constructor is constexpr, which a __constant__ definition
// needs (optix_programs.h).
struct Params {
    optix::Photons<RgbPhoton> photons;
    Luminance lum{};
    Vec3f const* x = nullptr;
    float* out = nullptr;
};
extern "C" {
__constant__ Params params;
}

namespace {
__forceinline__ __device__ Query query(uint32_t i) {
    Query q;
    q.x = params.x[i];
    q.u = 0.5f;
    q.r = 0.1f;
    q.time = 0.25f;
    return q;
}
} // namespace

// A pick with one host word (the hero channel as an int32_t, -1 for all channels) and a ray mask.
extern "C" __global__ void __raygen__pick() {
    uint32_t const i = optixGetLaunchIndex().x;
    int32_t const hero = i & 1 ? int32_t(i % 3) : -1;
    Picked const p =
        optix::pick(params.photons, query(i), hero, SeenLuminance{params.lum}, {0, 1, 0, 0x7F});
    params.out[i] = p ? p.scale : -1.0f;
}
extern "C" __global__ void __intersection__pick() {
    optix::photon_intersection(params.photons, Kernel::Cone, SeenLuminance{params.lum});
}
extern "C" __global__ void __anyhit__pick() {
    optix::photon_anyhit();
}

// A pick with host data on the caller's stack and an accept test.
extern "C" __global__ void __raygen__pick_shading() {
    uint32_t const i = optixGetLaunchIndex().x;
    Picked const p = optix::pick<Shading>(params.photons, query(i), {2, {0.0f, 0.0f, 1.0f}},
                                          ShadedLuminance{params.lum});
    params.out[i] = p ? p.scale : -1.0f;
}
extern "C" __global__ void __intersection__pick_shading() {
    optix::photon_intersection<Shading>(params.photons, Kernel::Uniform,
                                        ShadedLuminance{params.lum}, FacesNormal{params.photons});
}

// A pick with the library's weight.
extern "C" __global__ void __raygen__pick_luminance() {
    uint32_t const i = optixGetLaunchIndex().x;
    Picked const p =
        optix::pick(params.photons, query(i), 0u, RecordLuminance<RgbPhoton>{params.lum});
    params.out[i] = p ? p.scale : -1.0f;
}
extern "C" __global__ void __intersection__pick_luminance() {
    optix::photon_intersection(params.photons, Kernel::Cone,
                               RecordLuminance<RgbPhoton>{params.lum});
}

extern "C" __global__ void __raygen__gather() {
    uint32_t const i = optixGetLaunchIndex().x;
    FluxSum visit{params.photons, {}};
    optix::gather(params.photons, query(i), visit);
    params.out[i] = visit.sum.value(0) + visit.sum.value(1) + visit.sum.value(2);
}
extern "C" __global__ void __intersection__gather() {
    optix::gather_intersection(params.photons, Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() {
    optix::gather_anyhit<FluxSum>();
}

// The FixedSum payload of a beam program.
extern "C" __global__ void __intersection__beam() {
    FixedSum<3> s = optix::fixed_sum_payload();
    s.add(0, __uint_as_float(optixGetPayload_6()));
    optix::set_fixed_sum_payload(s);
}

extern "C" __global__ void __miss__lookup() {}
