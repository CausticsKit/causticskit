// Every oc::optix body in entry programs, as a host's module holds them, so a body that stops
// compiling for the device fails the build: with nvcc or clang CUDA (oc_optix_programs), and
// to OptiX-IR under mr-sanders' module flags (oc_optix_programs_ir). Compile only.
#include <opencaustics/optix_programs.h>

OC_NAMESPACE_USE
using namespace oc;

namespace {

// mr-sanders' pick weight: the luminance a camera path of hero channel `word` sees, all
// channels for -1 (photon_tree.h seen_luminance).
struct SeenLuminance {
    Luminance lum;
    OC_HD float operator()(RgbPhoton const& p, uint32_t word) const {
        int32_t const hero = static_cast<int32_t>(word);
        if (hero < 0)
            return lum(p.flux);
        return lum({hero == 0 ? p.flux.x : 0.0f, hero == 1 ? p.flux.y : 0.0f,
                    hero == 2 ? p.flux.z : 0.0f});
    }
    // Any other host type, e.g. an int that pick took as H and sent by pointer, fails the
    // build: pick converts a host value to its H, uint32_t by default.
    template <class T> OC_HD float operator()(RgbPhoton const&, T const&) const = delete;
};

// Host data past one word: a hero channel and the query's normal, for a face-normal test
// (Kern et al. 2023 sec. 3.6) on the photon's incident direction.
struct Shading {
    uint32_t hero;
    Vec3f n;
};
struct ShadedLuminance {
    Luminance lum;
    OC_HD float operator()(RgbPhoton const& p, Shading const& s) const {
        return SeenLuminance{lum}(p, s.hero);
    }
};
struct FacesNormal {
    RgbPhoton const* records;
    OC_HD bool operator()(uint32_t i, Shading const& s) const {
        return dot(records[i].dir, s.n) > 0.0f;
    }
};

// An order-independent gather (FixedSum).
struct FluxSum {
    RgbPhoton const* records;
    FixedSum<3> sum;
    OC_HD void operator()(uint32_t i, float w) {
        sum.add(0, records[i].flux.x * w);
        sum.add(1, records[i].flux.y * w);
        sum.add(2, records[i].flux.z * w);
    }
};

} // namespace

// Every member is initialized, so Params' constructor is constexpr, as a __constant__
// definition's must be (optix_programs.h).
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

// mr-sanders' pick (shade.cu:349-391, 838-845): one host word, the hero channel, an int32_t,
// -1 for all channels, and RayMask::All.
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

// Host data on the caller's stack, and an accept.
extern "C" __global__ void __raygen__pick_shading() {
    uint32_t const i = optixGetLaunchIndex().x;
    Picked const p = optix::pick<Shading>(params.photons, query(i), {2, {0.0f, 0.0f, 1.0f}},
                                          ShadedLuminance{params.lum});
    params.out[i] = p ? p.scale : -1.0f;
}
extern "C" __global__ void __intersection__pick_shading() {
    optix::photon_intersection<Shading>(params.photons, Kernel::Uniform,
                                        ShadedLuminance{params.lum},
                                        FacesNormal{params.photons.records});
}

// The library's weight.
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
    FluxSum visit{params.photons.records, {}};
    optix::gather(params.photons, query(i), visit);
    params.out[i] = visit.sum.value(0) + visit.sum.value(1) + visit.sum.value(2);
}
extern "C" __global__ void __intersection__gather() {
    optix::gather_intersection(params.photons, Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() {
    optix::gather_anyhit<FluxSum>();
}

// A beam program's sum (mr-sanders intersect_beam, trace.cu:781-797).
extern "C" __global__ void __intersection__beam() {
    FixedSum<3> s = optix::fixed_sum_payload();
    s.add(0, __uint_as_float(optixGetPayload_6()));
    optix::set_fixed_sum_payload(s);
}

extern "C" __global__ void __miss__lookup() {}
