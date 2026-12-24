// The emission guide: Power [Jen96], or pairs with visibility learning [CK20 4-5].
#include "guiding.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "distribution.h"
#include "fp_env.h"

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

void check(bool ok, char const* message) {
    if (!ok)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, message);
}

// Takes the credits of a cell with a relaxed exchange, as atomic_add adds them. (std::atomic_ref
// needs libc++ 19.)
uint64_t take(uint64_t& v) {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(
        _InterlockedExchange64(reinterpret_cast<long long volatile*>(&v), 0));
#else
    return __atomic_exchange_n(&v, uint64_t{0}, __ATOMIC_RELAXED);
#endif
}

} // namespace

struct CpuGuide::State : GuideLists {
    explicit State(CSKDeviceImpl* d)
        : GuideLists(d), table(d), vis(d), vis_beam(d), seen(d), seen_beam(d) {}

    // Rebuilds the table in place by [CK20 eq. 7] for the given t. U is the prior of each pair
    // and V the visibility over all passes (eq. 6): the surface and the beam visibility are each
    // divided by their maximum and the larger is kept [CK20 5]. Power learns nothing.
    void fold(float t) {
        if (pairs.empty())
            return;
        double ms = 0.0, mb = 0.0;
        for (size_t i = 0; i < seen.size(); ++i) {
            seen[i] += static_cast<double>(take(vis[i]));
            seen_beam[i] += static_cast<double>(take(vis_beam[i]));
            ms = std::max(ms, seen[i]);
            mb = std::max(mb, seen_beam[i]);
        }
        float* const m = table.func.data();
        double vsum = 0.0;
        for (size_t i = 0; i < seen.size(); ++i) {
            double const v =
                std::max(ms > 0.0 ? seen[i] / ms : 0.0, mb > 0.0 ? seen_beam[i] / mb : 0.0);
            m[i] = static_cast<float>(v);
            vsum += v;
        }
        for (size_t i = 0; i < seen.size(); ++i) {
            float const u = pairs[i / cells].prior / static_cast<float>(cells);
            m[i] = vsum > 0.0 ? t * u + (1.f - t) * m[i] / static_cast<float>(vsum) : u;
        }
        table.build();
    }

    // Forgets what was seen, so the table is the priors (M^1 = U in [CK20 eq. 7]).
    void reset() {
        std::fill(vis.begin(), vis.end(), uint64_t{0});
        std::fill(vis_beam.begin(), vis_beam.end(), uint64_t{0});
        std::fill(seen.begin(), seen.end(), 0.0);
        std::fill(seen_beam.begin(), seen_beam.end(), 0.0);
        fold(0.5f); // t unused: nothing seen
    }

    // Pairs: the tiles of all pairs in one table, pair p from row p * res. vis and vis_beam hold
    // the visibility of this pass by cell, and seen and seen_beam that of all passes [CK20 eq. 6].
    Distribution2D table;
    Buffer<uint64_t> vis, vis_beam;
    Buffer<double> seen, seen_beam;
};

CpuGuide::CpuGuide(CSKDeviceImpl* d) : CSKGuideImpl(d), s_(std::make_unique<State>(d)) {}
CpuGuide::~CpuGuide() = default;

void CpuGuide::clear() noexcept {
    generation_ = next_generation();
    *s_ = State(device);
}

void GuideLists::build(CSKGuideDesc const& desc) {
    FtzScope const ftz;
    bool const is_pairs = desc.kind == CSK_GUIDE_PAIRS;
    check(is_pairs || desc.kind == CSK_GUIDE_POWER, "CSKGuideDesc: unknown kind");
    check(desc.n_emitters, "CSKGuideDesc: no emitters");
    // No casters means both NULL and 0. One without the other is an error, not a caster-free guide.
    check(!is_pairs || !desc.n_casters == !desc.casters,
          "CSKGuideDesc: casters without n_casters, or n_casters without casters");
    check(desc.weights, "CSKGuideDesc: no weights");
    // Without emitters, emitter e is light e. Without casters, one caster has infinite radius.
    auto const light = [&](uint32_t e) { return desc.emitters ? desc.emitters[e].light : e; };
    auto const is_infinite = [&](uint32_t e) {
        return desc.emitters && desc.emitters[e].infinite != 0;
    };
    CSKCaster const everywhere{csk::kNone, {0.0f, 0.0f, 0.0f}, kInfinity};
    CSKCaster const* const casters = desc.n_casters ? desc.casters : &everywhere;
    uint64_t const n_casters = is_pairs && desc.n_casters ? desc.n_casters : 1;
    uint64_t const n = desc.n_emitters * n_casters;
    // Cell indices are int in the table and its samples. With n_photons the tile may be smaller
    // than the bound, so the cell count is checked again once the tile is known.
    uint32_t const bound = desc.tile_res ? desc.tile_res : 16;
    uint64_t constexpr limit = std::numeric_limits<int32_t>::max() - 1;
    auto const refuse_over = [&](uint64_t n_cells) {
        if (n_cells > limit || n > limit / n_cells)
            throw Failure(CSK_ERROR_OUT_OF_MEMORY, "CSKGuideDesc: more than 2^31 - 2 cells");
    };
    refuse_over(is_pairs && !desc.n_photons ? uint64_t{bound} * bound : 1);
    for (uint32_t e = 0; e < desc.n_emitters; ++e)
        check(light(e) != csk::kNone, "CSKGuideDesc: an emitter's id is kNone");
    for (uint32_t c = 0; is_pairs && c < n_casters; ++c) {
        CSKCaster const& k = casters[c];
        check(is_finite(k.center[0]) && is_finite(k.center[1]) && is_finite(k.center[2]) &&
                  k.radius >= 0.0f,
              "CSKGuideDesc: a caster's center is not finite, or its radius not >= 0");
        // Otherwise the pairs of a light overlap, with no first hit to assign a photon to one
        // pair [CK20 4.1], or the host must tell the samples of an infinite caster from the rest.
        check((k.id != csk::kNone && is_finite(k.radius)) || n_casters == 1,
              "CSKGuideDesc: a caster with id kNone or an infinite radius is not the only one");
    }
    for (uint64_t i = 0; i < n; ++i)
        check(is_finite(desc.weights[i]) && desc.weights[i] >= 0.0f,
              "CSKGuideDesc: a weight is negative or not finite");

    kind = desc.kind;
    n_emitters = desc.n_emitters;
    if (!is_pairs) {
        power.resize(n, "guide powers");
        power_cdf.resize(n + 1, "guide powers");
        lights.resize(n, "guide powers");
        infinite.resize(n, "guide powers");
        for (uint32_t e = 0; e < n; ++e) {
            power[e] = desc.weights[e];
            lights[e] = light(e);
            infinite[e] = is_infinite(e);
        }
        build_cdf_1d(power.data(), static_cast<int>(n), power_cdf.data(), power_int);
        // The density of sample() divides by n * power_int.
        check(power_int > 0.0f && is_finite(static_cast<float>(n) * power_int),
              "CSKGuideDesc: the weights' sum is 0 or not finite");
        return;
    }

    // One pair per (emitter, caster), emitter-major, with its weight over the sum of the weights
    // as its prior [CK20 4.2]. A pair is left out if its prior per cell is 0 in float, like a
    // light that NEE never draws, which path tracing alone weighs [CK20 eq. 8].
    float running = 0.f;
    for (uint64_t i = 0; i < n; ++i)
        running += desc.weights[i];
    check(running > 0.f && is_finite(running), "CSKGuideDesc: the weights' sum is 0 or not finite");
    // N / 4 cells over the pairs [CK20 4.3], at least 1 per pair and at most the bound. The
    // default bound of 16 has no source; it tested better than this size on most scenes.
    uint32_t tile = bound;
    if (desc.n_photons) {
        // >= 1, as their sum is > 0
        auto const n_weighed =
            std::count_if(desc.weights, desc.weights + n, [](float w) { return w > 0.0f; });
        double const side = std::sqrt(static_cast<double>(desc.n_photons) /
                                      (4.0 * static_cast<double>(n_weighed)));
        tile = std::clamp(static_cast<uint32_t>(side), 1u, tile);
    }
    uint64_t const n_cells = uint64_t{tile} * tile;
    refuse_over(n_cells);
    auto const kept = [&](uint64_t i) {
        return desc.weights[i] / running / static_cast<float>(n_cells) > 0.f;
    };
    uint64_t n_kept = 0;
    for (uint64_t i = 0; i < n; ++i)
        n_kept += kept(i);
    pairs.resize(n_kept, "guide pairs");
    CSKGuidePair* p = pairs.data();
    for (uint32_t e = 0; e < desc.n_emitters; ++e)
        for (uint32_t c = 0; c < n_casters; ++c) {
            if (!kept(e * n_casters + c))
                continue;
            CSKCaster const& k = casters[c];
            p->light = light(e);
            p->target = k.id;
            std::memcpy(p->center, k.center, sizeof p->center);
            p->radius = k.radius;
            p->prior = desc.weights[e * n_casters + c] / running;
            p->infinite = is_infinite(e);
            ++p;
        }
    res = tile;
    cells = tile * tile;
}

CSKGuideData GuideLists::data() const {
    CSKGuideData d{};
    d.kind = kind;
    if (kind == CSK_GUIDE_PAIRS) {
        d.pairs = pairs.data();
        d.n_pairs = static_cast<uint32_t>(pairs.size());
        d.cells = cells;
        d.table_nu = static_cast<int32_t>(res);
        d.table_nv = static_cast<int32_t>(pairs.size() * res);
    } else {
        d.power = power.data();
        d.power_cdf = power_cdf.data();
        d.power_int = power_int;
        d.lights = lights.data();
        d.infinite = infinite.data();
        d.n_lights = static_cast<uint32_t>(lights.size());
    }
    return d;
}

void CpuGuide::build(CSKGuideDesc const& desc) {
    FtzScope const ftz;
    auto const start = std::chrono::steady_clock::now();
    try {
        State& s = *s_;
        s.build(desc);
        if (s.kind == CSK_GUIDE_PAIRS) {
            std::size_t const n = s.pairs.size() * s.cells;
            s.table.resize(static_cast<int>(s.res), static_cast<int>(s.pairs.size() * s.res),
                           "guide table");
            s.vis.resize(n, "guide feedback");
            s.vis_beam.resize(n, "guide feedback");
            s.seen.resize(n, "guide feedback");
            s.seen_beam.resize(n, "guide feedback");
            s.reset();
        }
    } catch (...) {
        *s_ = State(device);
        throw;
    }
    std::chrono::duration<double> const seconds = std::chrono::steady_clock::now() - start;
    device->add_stat("guide.build_seconds", seconds.count());
}

void CpuGuide::update(uint32_t pass) {
    if (s_->kind != CSK_GUIDE_PAIRS)
        return; // Power learns nothing; the generation stays, so no copy is redone
    FtzScope const ftz;
    // Photon pass k is CK20's pass n = k + 1: t = 1/n [CK20 5].
    s_->fold(1.0f / static_cast<float>(uint64_t{pass} + 1));
    generation_ = next_generation();
}

void CpuGuide::reset() {
    FtzScope const ftz;
    s_->reset();
    generation_ = next_generation();
}

CSKGuideData CpuGuide::data() const {
    State& s = *s_;
    CSKGuideData d = s.data();
    d.generation = generation_;
    if (s.kind == CSK_GUIDE_PAIRS) {
        Distribution2DView const t = s.table.view();
        d.table_func = t.func;
        d.table_cdf = t.cdf;
        d.table_row_int = t.row_int;
        d.table_marg_cdf = t.marg_cdf;
        d.table_marg_int = t.marg_int;
        d.feedback_surface = s.vis.data();
        d.feedback_beam = s.vis_beam.data();
        d.n_feedback = static_cast<uint32_t>(s.vis.size());
    }
    return d;
}

double const* CpuGuide::visibility(CSKChannel channel) const {
    return (channel == CSK_CHANNEL_BEAM ? s_->seen_beam : s_->seen).data();
}

} // namespace detail
CSK_NAMESPACE_END
