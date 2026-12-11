// The emission guide: Power [Jen96], or CK20's pairs with visibility learning, moved
// from mr-sanders render/caustics/caustic_guiding.cpp (230e2ac).
#include "guiding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "distribution.h"
#include "fp_env.h"

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::detail::Buffer;
using csk::detail::Failure;

void check(bool ok, char const* message) {
    if (!ok)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, message);
}

// What store() writes before the learned arrays: the guide's kind, its desc's emitter
// count, and its pairs and cells; then a BlobId per pair (Power: per emitter).
struct BlobHeader {
    uint32_t magic, version, kind, n_pairs, cells, n_emitters;
};
// A pair's light, caster and infinite flag; Power: an emitter's light, kNone and flag.
using BlobId = std::array<uint32_t, 3>;
constexpr uint32_t kMagic = 0x4447434fu; // "OCGD"
constexpr uint32_t kVersion = 3;
// Per cell: the table, every pass's visibility and this pass's, surface and beam.
constexpr size_t kCellBytes = sizeof(float) + 2 * sizeof(double) + 2 * sizeof(uint64_t);

template <class T> T read(unsigned char const* p, size_t i) {
    T v;
    std::memcpy(&v, p + i * sizeof(T), sizeof(T));
    return v;
}

// A cell's credits, taken with a relaxed exchange as csk::detail::atomic_add adds them
// (std::atomic_ref needs libc++ 19).
uint64_t take(uint64_t& v) {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(
        _InterlockedExchange64(reinterpret_cast<long long volatile*>(&v), 0));
#else
    return __atomic_exchange_n(&v, uint64_t{0}, __ATOMIC_RELAXED);
#endif
}

} // namespace

struct CSKGuideImpl::State {
    explicit State(CSKDeviceImpl* d)
        : pairs(d), table(d), vis(d), vis_beam(d), seen(d), seen_beam(d), power(d), power_cdf(d),
          lights(d), infinite(d) {}

    bool empty() const { return pairs.empty() && lights.empty(); }

    // What a load must match, so learned cells stay with their lights and casters.
    size_t n_ids() const { return kind == CSK_GUIDE_PAIRS ? pairs.size() : lights.size(); }
    BlobId id(size_t i) const {
        if (kind == CSK_GUIDE_PAIRS)
            return {pairs[i].light, pairs[i].target, pairs[i].infinite};
        return {lights[i], csk::kNone, infinite[i]};
    }

    // mr-sanders CausticGuiding::update_from_feedback, given its t: eq. 7 with U each
    // pair's prior and V every pass's (eq. 6); surface and beam visibility each over its
    // maximum, the larger kept [CK20 5]. The table is rebuilt in place; Power learns nothing.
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

    // mr-sanders CausticGuiding::reset: nothing seen, so the table is the priors.
    void reset() {
        std::fill(vis.begin(), vis.end(), uint64_t{0});
        std::fill(vis_beam.begin(), vis_beam.end(), uint64_t{0});
        std::fill(seen.begin(), seen.end(), 0.0);
        std::fill(seen_beam.begin(), seen_beam.end(), 0.0);
        fold(0.5f); // its update_from_feedback(0)
    }

    CSKGuideKind kind = CSK_GUIDE_POWER;
    uint32_t n_emitters = 0, res = 0, cells = 0;
    // Pairs [CK20 4.1-4.2]: every pair's tile in one table, pair p's at rows p * res;
    // this pass's visibility by cell, surface and beam, and every pass's (eq. 6 V).
    Buffer<CSKGuidePair> pairs;
    csk::detail::Distribution2D table;
    Buffer<uint64_t> vis, vis_beam;
    Buffer<double> seen, seen_beam;
    // Power [Jen96]: the host's powers, their cdf, ids and infinite flags.
    Buffer<float> power, power_cdf;
    float power_int = 0.0f;
    Buffer<uint32_t> lights;
    Buffer<uint8_t> infinite;
};

CSKGuideImpl::CSKGuideImpl(CSKDeviceImpl* d) : Object(d), s_(new State(d)) {}
CSKGuideImpl::~CSKGuideImpl() {
    delete s_;
}

void CSKGuideImpl::clear() noexcept {
    generation_ = csk::detail::next_generation();
    *s_ = State(device);
}

void CSKGuideImpl::build(CSKGuideDesc const& desc) {
    csk::detail::FtzScope const ftz;
    auto const start = std::chrono::steady_clock::now();
    auto const built = [&] {
        std::chrono::duration<double> const seconds = std::chrono::steady_clock::now() - start;
        device->add_stat("guide.build_seconds", seconds.count());
    };
    try {
        bool const is_pairs = desc.kind == CSK_GUIDE_PAIRS;
        check(is_pairs || desc.kind == CSK_GUIDE_POWER, "CSKGuideDesc: unknown kind");
        check(desc.n_emitters && desc.emitters, "CSKGuideDesc: no emitters");
        check(!is_pairs || (desc.n_casters && desc.casters), "CSKGuideDesc: no casters");
        check(desc.weights, "CSKGuideDesc: no weights");
        // Cells are int in the table and its samples.
        uint32_t const res = desc.tile_res ? desc.tile_res : 16;
        uint64_t const n_casters = is_pairs ? desc.n_casters : 1;
        uint64_t const n = desc.n_emitters * n_casters;
        uint64_t const cells = is_pairs ? uint64_t{res} * res : 1;
        uint64_t constexpr limit = std::numeric_limits<int32_t>::max() - 1;
        if (cells > limit || n > limit / cells)
            throw Failure(CSK_ERROR_OUT_OF_MEMORY, "CSKGuideDesc: more than 2^31 - 2 cells");
        for (uint32_t e = 0; e < desc.n_emitters; ++e)
            check(desc.emitters[e].light != csk::kNone, "CSKGuideDesc: an emitter's id is kNone");
        for (uint32_t c = 0; is_pairs && c < desc.n_casters; ++c) {
            CSKCaster const& k = desc.casters[c];
            check(csk::detail::is_finite(k.center[0]) && csk::detail::is_finite(k.center[1]) &&
                      csk::detail::is_finite(k.center[2]) && k.radius >= 0.0f,
                  "CSKGuideDesc: a caster's center is not finite, or its radius not >= 0");
            // Else a light's pairs overlap with no first hit to keep a photon to one [CK20 4.1],
            // or a host tells an infinite one's samples from the others'.
            check((k.id != csk::kNone && csk::detail::is_finite(k.radius)) || desc.n_casters == 1,
                  "CSKGuideDesc: a caster with id kNone or an infinite radius is not the only one");
        }
        for (uint64_t i = 0; i < n; ++i)
            check(csk::detail::is_finite(desc.weights[i]) && desc.weights[i] >= 0.0f,
                  "CSKGuideDesc: a weight is negative or not finite");

        State& s = *s_;
        s.n_emitters = desc.n_emitters;
        if (!is_pairs) {
            s.power.resize(n, "guide powers");
            s.power_cdf.resize(n + 1, "guide powers");
            s.lights.resize(n, "guide powers");
            s.infinite.resize(n, "guide powers");
            for (uint32_t e = 0; e < n; ++e) {
                s.power[e] = desc.weights[e];
                s.lights[e] = desc.emitters[e].light;
                s.infinite[e] = desc.emitters[e].infinite != 0;
            }
            csk::detail::build_cdf_1d(s.power.data(), static_cast<int>(n), s.power_cdf.data(),
                                      s.power_int);
            // sample()'s density divides by n * power_int.
            check(s.power_int > 0.0f && csk::detail::is_finite(static_cast<float>(n) * s.power_int),
                  "CSKGuideDesc: the weights' sum is 0 or not finite");
            built();
            return;
        }

        // mr-sanders build: a pair per (emitter, caster), emitter-major, its prior its
        // weight over their sum [CK20 4.2]. A pair whose prior per cell is 0 in float (its
        // weight 0, or too small) has no mass, so it is left out, as mr-sanders leaves out
        // the lights NEE never draws [CK20 eq. 8].
        float running = 0.f;
        for (uint64_t i = 0; i < n; ++i)
            running += desc.weights[i];
        check(running > 0.f && csk::detail::is_finite(running),
              "CSKGuideDesc: the weights' sum is 0 or not finite");
        auto const kept = [&](uint64_t i) {
            return desc.weights[i] / running / static_cast<float>(cells) > 0.f;
        };
        uint64_t n_kept = 0;
        for (uint64_t i = 0; i < n; ++i)
            n_kept += kept(i);
        s.pairs.resize(n_kept, "guide pairs");
        CSKGuidePair* p = s.pairs.data();
        for (uint32_t e = 0; e < desc.n_emitters; ++e)
            for (uint32_t c = 0; c < desc.n_casters; ++c) {
                if (!kept(e * n_casters + c))
                    continue;
                CSKCaster const& k = desc.casters[c];
                p->light = desc.emitters[e].light;
                p->target = k.id;
                std::memcpy(p->center, k.center, sizeof p->center);
                p->radius = k.radius;
                p->prior = desc.weights[e * n_casters + c] / running;
                p->infinite = desc.emitters[e].infinite != 0;
                ++p;
            }

        s.res = res;
        s.cells = res * res;
        s.table.resize(static_cast<int>(res), static_cast<int>(n_kept * res), "guide table");
        s.vis.resize(n_kept * cells, "guide feedback");
        s.vis_beam.resize(n_kept * cells, "guide feedback");
        s.seen.resize(n_kept * cells, "guide feedback");
        s.seen_beam.resize(n_kept * cells, "guide feedback");
        s.kind = CSK_GUIDE_PAIRS;
        s.reset();
        built();
    } catch (...) {
        *s_ = State(device);
        throw;
    }
}

void CSKGuideImpl::update(uint32_t pass) {
    if (s_->kind != CSK_GUIDE_PAIRS)
        return; // Power learns nothing: its generation stays, so no copy is redone
    csk::detail::FtzScope const ftz;
    // mr-sanders' t = 1 / (pass_index + 2) with pass_index = pass - 1 [CK20 5: 1/n].
    s_->fold(1.0f / static_cast<float>(uint64_t{pass} + 1));
    generation_ = csk::detail::next_generation();
}

void CSKGuideImpl::reset() {
    csk::detail::FtzScope const ftz;
    s_->reset();
    generation_ = csk::detail::next_generation();
}

// mr-sanders add_visibility: credit()'s add, so sums are exact, or 2^64 - 1 past it, in any
// order (PLAN.md 6). Each word is copied out as bytes: a uint64_t (unsigned long on LP64)
// glvalue may not read an unsigned long long ([basic.lval] p11), but unsigned char may.
void CSKGuideImpl::add_feedback(CSKChannel channel, void const* fixed, uint32_t n) {
    if (s_->kind != CSK_GUIDE_PAIRS)
        throw Failure(CSK_ERROR_INVALID_OPERATION, "cskGuideAddFeedback: not a Pairs guide");
    auto& vis = channel == CSK_CHANNEL_BEAM ? s_->vis_beam : s_->vis;
    check(n == vis.size(), "cskGuideAddFeedback: n is not CSKGuideData.n_feedback");
    auto const* bytes = static_cast<unsigned char const*>(fixed);
    for (size_t i = 0; i < n; ++i) {
        uint64_t f;
        std::memcpy(&f, bytes + i * sizeof f, sizeof f);
        if (f)
            csk::detail::atomic_add(&vis[i], f);
    }
}

CSKGuideData CSKGuideImpl::data() const {
    State& s = *s_;
    CSKGuideData d{};
    d.kind = s.kind;
    d.generation = generation_;
    if (s.kind == CSK_GUIDE_PAIRS) {
        d.pairs = s.pairs.data();
        d.n_pairs = static_cast<uint32_t>(s.pairs.size());
        d.cells = s.cells;
        csk::detail::Distribution2DView const t = s.table.view();
        d.table_func = t.func;
        d.table_cdf = t.cdf;
        d.table_row_int = t.row_int;
        d.table_marg_cdf = t.marg_cdf;
        d.table_marg_int = t.marg_int;
        d.table_nu = t.nu;
        d.table_nv = t.nv;
        d.feedback_surface = s.vis.data();
        d.feedback_beam = s.vis_beam.data();
        d.n_feedback = static_cast<uint32_t>(s.vis.size());
    } else {
        d.power = s.power.data();
        d.power_cdf = s.power_cdf.data();
        d.power_int = s.power_int;
        d.lights = s.lights.data();
        d.infinite = s.infinite.data();
        d.n_lights = static_cast<uint32_t>(s.lights.size());
    }
    return d;
}

double const* CSKGuideImpl::visibility(CSKChannel channel) const {
    return (channel == CSK_CHANNEL_BEAM ? s_->seen_beam : s_->seen).data();
}

std::size_t CSKGuideImpl::store(void* buffer, std::size_t size) const {
    State& s = *s_;
    if (s.empty())
        throw Failure(CSK_ERROR_INVALID_OPERATION, "cskGuideStore: the guide is empty");
    size_t const n = s.seen.size(), m = s.n_ids();
    size_t const need = sizeof(BlobHeader) + m * sizeof(BlobId) + n * kCellBytes;
    if (!buffer || size < need)
        return need;
    BlobHeader const h{
        kMagic,  kVersion,    static_cast<uint32_t>(s.kind), static_cast<uint32_t>(s.pairs.size()),
        s.cells, s.n_emitters};
    auto* p = static_cast<unsigned char*>(buffer);
    std::memcpy(p, &h, sizeof h);
    p += sizeof h;
    auto const put = [&](void const* src, size_t bytes) {
        if (bytes)
            std::memcpy(p, src, bytes);
        p += bytes;
    };
    for (size_t i = 0; i < m; ++i) {
        BlobId const id = s.id(i);
        put(id.data(), sizeof id);
    }
    put(s.table.func.data(), n * sizeof(float));
    put(s.seen.data(), n * sizeof(double));
    put(s.seen_beam.data(), n * sizeof(double));
    put(s.vis.data(), n * sizeof(uint64_t));
    put(s.vis_beam.data(), n * sizeof(uint64_t));
    return need;
}

void CSKGuideImpl::load(void const* buffer, std::size_t size) {
    State& s = *s_;
    if (s.empty())
        throw Failure(CSK_ERROR_INVALID_OPERATION, "cskGuideLoad: the guide is empty");
    BlobHeader h;
    check(size >= sizeof h, "cskGuideLoad: not a guide's state");
    std::memcpy(&h, buffer, sizeof h);
    check(h.magic == kMagic && h.version == kVersion,
          "cskGuideLoad: not a guide's state, or another version's");
    check(h.kind == static_cast<uint32_t>(s.kind) && h.n_pairs == s.pairs.size() &&
              h.cells == s.cells && h.n_emitters == s.n_emitters,
          "cskGuideLoad: stored from another guide's desc");
    size_t const n = s.seen.size(), m = s.n_ids();
    check(size == sizeof h + m * sizeof(BlobId) + n * kCellBytes,
          "cskGuideLoad: the size does not match");
    auto const* const ids = static_cast<unsigned char const*>(buffer) + sizeof h;
    for (size_t i = 0; i < m; ++i)
        check(read<BlobId>(ids, i) == s.id(i), "cskGuideLoad: stored for other lights or casters");
    auto const* const p = ids + m * sizeof(BlobId);
    auto const* const p_seen = p + n * sizeof(float);
    // A late update can flush a tiny pair's unseen cells to 0 (t u < FLT_MIN), which sample()
    // never picks, but no guide is without mass; the values are checked under FTZ/DAZ, as the
    // table's build sees them.
    csk::detail::FtzScope const ftz;
    bool mass = n == 0;
    for (size_t i = 0; i < n; ++i) {
        float const f = read<float>(p, i);
        double const a = read<double>(p_seen, i), b = read<double>(p_seen, n + i);
        check(csk::detail::is_finite(f) && f >= 0.0f && std::isfinite(a) && a >= 0.0 &&
                  std::isfinite(b) && b >= 0.0,
              "cskGuideLoad: a cell or a sum is negative, or not finite");
        mass = mass || f > 0.0f;
    }
    check(mass, "cskGuideLoad: no cell has mass");

    if (n) {
        std::memcpy(s.table.func.data(), p, n * sizeof(float));
        std::memcpy(s.seen.data(), p_seen, n * sizeof(double));
        std::memcpy(s.seen_beam.data(), p_seen + n * sizeof(double), n * sizeof(double));
        std::memcpy(s.vis.data(), p_seen + 2 * n * sizeof(double), n * sizeof(uint64_t));
        std::memcpy(s.vis_beam.data(), p_seen + 2 * n * sizeof(double) + n * sizeof(uint64_t),
                    n * sizeof(uint64_t));
        s.table.build();
    }
    generation_ = csk::detail::next_generation();
}

// The density sample() gives a photon from each cell: the table's pdf, as
// sample_cdf_1d's, over the pair count [CK20 eqs. 3-4].
void CSKGuideImpl::debug_image(float* out, uint32_t* width, uint32_t* height) const {
    State const& s = *s_;
    csk::detail::Distribution2DView const t = s.table.view();
    *width = s.pairs.empty() ? 0 : s.res;
    *height = static_cast<uint32_t>(t.nv);
    if (!out)
        return;
    auto const n = static_cast<float>(s.pairs.size());
    for (int r = 0; r < t.nv; ++r) {
        float const pdf_v =
            t.marg_int > 0.0f ? t.row_int[r] / t.marg_int : 1.0f / static_cast<float>(t.nv);
        for (int c = 0; c < t.nu; ++c) {
            float const pdf_u =
                t.row_int[r] > 0.0f ? t.row(r)[c] / t.row_int[r] : 1.0f / static_cast<float>(t.nu);
            float const pdf = pdf_v * pdf_u;
            out[static_cast<size_t>(r) * static_cast<size_t>(t.nu) + static_cast<size_t>(c)] =
                pdf / n;
        }
    }
}

CSK_API_NAMESPACE_END
