// libFuzzer over guides: cskGuideBuild from Pairs and Power descs, credits,
// cskGuideAddFeedback, cskGuideUpdate, a store and load round trip, and cskGuideLoad on the
// input's bytes, the API's one decoder (OSS-Fuzz holds file decoders' targets), each outcome
// checked against causticskit.h.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

#include "fuzz.h"

namespace {

CSKGuideData data(csk::Guide const& g) {
    CSKGuideData d{};
    CSK_FUZZ_CHECK(cskGuideGetData(g.get(), &d));
    return d;
}

// No Pairs sample, even at the ends of [0, 1), has density 0 (test_guide
// PairsWithoutMassAreLeftOut).
bool sampled_with_mass(csk::Guide const& g) {
    float constexpr top = csk::detail::one_minus_epsilon;
    for (float uy : {0.0f, top})
        for (float ux : {0.0f, top})
            if (!(csk::guide::sample(g.view(), 0, {0.5f, 0.5f}, {ux, uy}).density > 0.0f))
                return false;
    return true;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(uint8_t const* bytes, size_t size) {
    FuzzedDataProvider p(bytes, size);
    cskfuzz::Serial& s = cskfuzz::serial();
    s.start(p);

    // Weights NaN, negative or all 0, casters with no or non-finite bounds, any tile_res.
    bool const pairs = p.ConsumeBool();
    std::vector<CSKEmitter> emitters(p.ConsumeIntegralInRange<uint32_t>(0, 8));
    std::vector<CSKCaster> casters(pairs ? p.ConsumeIntegralInRange<uint32_t>(0, 8) : 0);
    for (CSKEmitter& e : emitters)
        e = {p.ConsumeIntegral<uint32_t>(), p.ConsumeIntegral<uint32_t>()};
    for (CSKCaster& c : casters)
        c = {p.ConsumeIntegral<uint32_t>(),
             {cskfuzz::any_float(p), cskfuzz::any_float(p), cskfuzz::any_float(p)},
             cskfuzz::any_float(p)};
    std::vector<float> weights(emitters.size() * (pairs ? casters.size() : 1));
    for (float& w : weights)
        w = cskfuzz::any_float(p);
    csk::GuideDesc const desc =
        pairs ? csk::GuideDesc::pairs(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                      casters.data(), static_cast<uint32_t>(casters.size()),
                                      weights.data(), p.ConsumeIntegral<uint32_t>())
              : csk::GuideDesc::power(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                      weights.data());

    // A refused build leaves the guide empty, holding nothing (causticskit.h:450-453).
    csk::Guide g(s.device);
    bool const built = g.build(desc);
    CSKError const e = s.error();
    CSKGuideData const d = data(g);
    // Weights finite and >= 0 (causticskit.h:389-391), compared under DAZ as the build does.
    CSK_FUZZ_CHECK(!built || std::all_of(weights.begin(), weights.end(),
                                         [](float w) { return std::isfinite(w) && w > -FLT_MIN; }));
    CSK_FUZZ_CHECK(built
                       ? e == CSK_ERROR_NONE && (d.kind != CSK_GUIDE_PAIRS || sampled_with_mass(g))
                       : (e == CSK_ERROR_INVALID_ARGUMENT || e == CSK_ERROR_OUT_OF_MEMORY) &&
                             d.n_pairs == 0 && d.n_lights == 0 && d.n_feedback == 0 &&
                             s.device.stat("memory.bytes") == 0.0);

    // Credits and added feedback sum exactly, stopping at 2^64 - 1 (causticskit.h:431-433,
    // 459-464; guide.h quantize). Only a Pairs guide takes feedback, here twice, so that cells
    // from 2^63 stop.
    uint32_t const n = d.n_feedback;
    std::vector<uint64_t> want[2] = {std::vector<uint64_t>(n), std::vector<uint64_t>(n)};
    auto const add = [](uint64_t& x, uint64_t v) { x = x > UINT64_MAX - v ? UINT64_MAX : x + v; };
    for (uint32_t k = p.ConsumeIntegralInRange<uint32_t>(0, 16); k > 0; --k) {
        auto const c = p.ConsumeBool() ? csk::guide::Channel::Beam : csk::guide::Channel::Surface;
        uint32_t const id = p.ConsumeIntegralInRange<uint32_t>(0, n); // n is past the end
        float const w = cskfuzz::any_float(p);
        csk::guide::credit(g.feedback(), c, id, w);
        if (id < n)
            add(want[static_cast<int>(c)][id], csk::guide::quantize(w));
    }
    uint64_t const a = p.ConsumeIntegral<uint64_t>(), b = p.ConsumeIntegral<uint64_t>();
    std::vector<uint64_t> fixed(n);
    for (uint32_t i = 0; i < n; ++i)
        fixed[i] = a + b * i;
    auto const c = p.ConsumeBool() ? csk::guide::Channel::Beam : csk::guide::Channel::Surface;
    uint32_t const m = p.ConsumeBool() ? n : p.ConsumeIntegral<uint32_t>();
    bool const added = g.add_feedback(c, fixed.data(), m) && g.add_feedback(c, fixed.data(), m);
    CSKError const fe = s.error();
    if (d.kind == CSK_GUIDE_PAIRS) {
        CSK_FUZZ_CHECK(added == (m == n) &&
                       fe == (added ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT));
        for (uint32_t i = 0; added && i < n; ++i) {
            add(want[static_cast<int>(c)][i], fixed[i]);
            add(want[static_cast<int>(c)][i], fixed[i]);
        }
        CSK_FUZZ_CHECK(!n ||
                       (!std::memcmp(d.feedback_surface, want[0].data(), n * sizeof(uint64_t)) &&
                        !std::memcmp(d.feedback_beam, want[1].data(), n * sizeof(uint64_t))));
    } else {
        CSK_FUZZ_CHECK(!added && (fe == CSK_ERROR_INVALID_OPERATION ||
                                  (m != n && fe == CSK_ERROR_INVALID_ARGUMENT)));
    }

    // Before photon pass k >= 1 (causticskit.h:454-456).
    uint32_t const pass = p.ConsumeIntegral<uint32_t>();
    bool const updated = g.update(pass);
    CSK_FUZZ_CHECK(updated == (pass >= 1) &&
                   s.error() == (updated ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT));
    CSK_FUZZ_CHECK(!updated || d.kind != CSK_GUIDE_PAIRS || sampled_with_mass(g));

    // What a guide stores, it loads, and stores again as it was; a load refused changes
    // nothing (causticskit.h:468-474).
    std::vector<uint8_t> const blob = g.store();
    CSK_FUZZ_CHECK(blob.empty() != built &&
                   s.error() == (built ? CSK_ERROR_NONE : CSK_ERROR_INVALID_OPERATION));
    if (built)
        CSK_FUZZ_CHECK(g.load(blob) && s.error() == CSK_ERROR_NONE && g.store() == blob);
    auto const load = [&](std::vector<uint8_t> const& state) {
        std::vector<uint8_t> const before = g.store();
        uint32_t const generation = data(g).generation;
        s.error();
        if (g.load(state)) {
            CSK_FUZZ_CHECK(built && s.error() == CSK_ERROR_NONE);
        } else {
            CSKError const le = s.error();
            CSK_FUZZ_CHECK(le ==
                           (built ? CSK_ERROR_INVALID_ARGUMENT : CSK_ERROR_INVALID_OPERATION));
            CSK_FUZZ_CHECK(g.store() == before && data(g).generation == generation);
            s.error();
        }
    };
    // The stored blob with bytes the input sets, which reaches the cells' checks, then the
    // input's own bytes.
    std::vector<uint8_t> changed = blob;
    for (uint32_t k = p.ConsumeIntegralInRange<uint32_t>(0, 4); k > 0 && !changed.empty(); --k)
        changed[p.ConsumeIntegralInRange<size_t>(0, changed.size() - 1)] =
            p.ConsumeIntegral<uint8_t>();
    load(changed);
    load(p.ConsumeRemainingBytes<uint8_t>());

    g = {};
    s.finish();
    return 0;
}
