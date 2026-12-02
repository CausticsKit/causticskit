// mr-sanders at 230e2ac, verbatim, for the guide's parity tests: math/sampling.h
// (build_cdf_1d, Distribution2D's storage), render/caustics/caustic_tags.h (kGuideRes,
// CausticPair, quantize_visibility) and caustic_guiding.{h,cpp}. Changes: build() takes
// each pair's importance, which the host computes now (PLAN.md 2), instead of computing
// it from a LightSampler; members are public; record_visibility and
// record_visibility_beam are one function with a flag.
#pragma once

#include <opencaustics/math.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <vector>

namespace mrs {

using oc::Vec3f;

inline void build_cdf_1d(float const* f, int n, float* cdf, float& func_int) {
    cdf[0] = 0.0f;
    for (int i = 0; i < n; ++i)
        cdf[i + 1] = cdf[i] + f[i] / static_cast<float>(n);
    func_int = cdf[n];
    if (func_int > 0.0f)
        for (int i = 1; i <= n; ++i)
            cdf[i] /= func_int;
    else
        for (int i = 1; i <= n; ++i)
            cdf[i] = static_cast<float>(i) / static_cast<float>(n);
}

struct Distribution2D {
    std::vector<float> func, cdf, row_int, marg_cdf;
    float marg_int = 0.0f;
    int nu = 0, nv = 0;

    Distribution2D() = default;
    Distribution2D(std::vector<float> const& d, int nu_, int nv_)
        : func(d), cdf(static_cast<size_t>(nv_) * static_cast<size_t>(nu_ + 1)),
          row_int(static_cast<size_t>(nv_)), marg_cdf(static_cast<size_t>(nv_) + 1), nu(nu_),
          nv(nv_) {
        for (int v = 0; v < nv; ++v)
            build_cdf_1d(func.data() + static_cast<size_t>(v) * static_cast<size_t>(nu), nu,
                         cdf.data() + static_cast<size_t>(v) * static_cast<size_t>(nu + 1),
                         row_int[static_cast<size_t>(v)]);
        build_cdf_1d(row_int.data(), nv, marg_cdf.data(), marg_int);
    }
};

inline constexpr int kGuideRes = 16;
inline constexpr int kGuideCells = kGuideRes * kGuideRes;

struct CausticPair {
    uint32_t light_id;
    uint32_t target_object;
    Vec3f target_center;
    float target_radius;
    float prior;
    bool infinite_light;
};

inline uint64_t quantize_visibility(float weight) {
    constexpr float kFix = 16777216.0f;
    if (!(weight > 0.0f))
        return 0;
    return static_cast<uint64_t>(std::min(weight, 1e6f) * kFix);
}

inline void credit(std::vector<std::atomic<uint64_t>>& vis, uint32_t pair, uint32_t cell,
                   float weight) {
    size_t const i = static_cast<size_t>(pair) * kGuideCells + cell;
    if (cell >= kGuideCells || i >= vis.size())
        return;
    if (uint64_t const q = quantize_visibility(weight))
        vis[i].fetch_add(q, std::memory_order_relaxed);
}

struct Emitter {
    uint32_t light_id;
    bool infinite;
};
struct Caster {
    uint32_t object_index;
    Vec3f center;
    float radius;
};

struct CausticGuiding {
    // importance[e * casters.size() + c]
    void build(std::vector<Emitter> const& emitters, std::vector<Caster> const& casters,
               std::vector<float> const& importance) {
        pairs_.clear();
        float running = 0.f;
        size_t k = 0;
        for (auto const& em : emitters) {
            for (auto const& c : casters) {
                CausticPair p;
                p.light_id = em.light_id;
                p.target_object = c.object_index;
                p.target_center = c.center;
                p.target_radius = c.radius;
                p.prior = importance[k++]; // normalised below
                p.infinite_light = em.infinite;
                pairs_.push_back(p);
                running += p.prior;
            }
        }
        if (running <= 0.f) {
            pairs_.clear();
            return;
        }

        for (auto& p : pairs_)
            p.prior /= running;
        reset();
    }

    void record_visibility(uint32_t pair_index, uint32_t cell, float weight, bool beams) {
        credit(beams ? vis_beam_ : vis_, pair_index, cell, weight);
    }

    void add_visibility(std::span<unsigned long long const> fixed, bool beams) {
        auto& vis = beams ? vis_beam_ : vis_;
        for (size_t i = 0; i < std::min(fixed.size(), vis.size()); ++i)
            if (fixed[i])
                vis[i].fetch_add(fixed[i], std::memory_order_relaxed);
    }

    void update_from_feedback(int pass_index) {
        double ms = 0.0, mb = 0.0;
        for (size_t i = 0; i < seen_.size(); ++i) {
            seen_[i] += static_cast<double>(vis_[i].exchange(0, std::memory_order_relaxed));
            seen_beam_[i] +=
                static_cast<double>(vis_beam_[i].exchange(0, std::memory_order_relaxed));
            ms = std::max(ms, seen_[i]);
            mb = std::max(mb, seen_beam_[i]);
        }
        std::vector<float> m(seen_.size());
        double vsum = 0.0;
        for (size_t i = 0; i < m.size(); ++i) {
            double const v =
                std::max(ms > 0.0 ? seen_[i] / ms : 0.0, mb > 0.0 ? seen_beam_[i] / mb : 0.0);
            m[i] = static_cast<float>(v);
            vsum += v;
        }
        float const t = 1.0f / static_cast<float>(pass_index + 2);
        for (size_t i = 0; i < m.size(); ++i) {
            float const u = pairs_[i / kGuideCells].prior / static_cast<float>(kGuideCells);
            m[i] = vsum > 0.0 ? t * u + (1.f - t) * m[i] / static_cast<float>(vsum) : u;
        }
        table_ = Distribution2D(m, kGuideRes, static_cast<int>(pairs_.size()) * kGuideRes);
    }

    void reset() {
        size_t const n = pairs_.size() * kGuideCells;
        vis_ = std::vector<std::atomic<uint64_t>>(n);
        vis_beam_ = std::vector<std::atomic<uint64_t>>(n);
        seen_.assign(n, 0.0);
        seen_beam_.assign(n, 0.0);
        update_from_feedback(0);
    }

    std::vector<CausticPair> pairs_;
    Distribution2D table_;
    std::vector<std::atomic<uint64_t>> vis_, vis_beam_;
    std::vector<double> seen_, seen_beam_;
};

} // namespace mrs
