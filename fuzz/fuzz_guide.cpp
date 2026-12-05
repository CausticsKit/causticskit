// libFuzzer over guides: ocGuideBuild from Pairs and Power descs, credits,
// ocGuideAddFeedback, ocGuideUpdate, a store and load round trip, and ocGuideLoad on the
// input's bytes, the API's one decoder (OSS-Fuzz holds file decoders' targets), each outcome
// checked against opencaustics.h.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

#include "fuzz.h"

namespace {

OCGuideData data(oc::Guide const& g) {
    OCGuideData d{};
    OC_FUZZ_CHECK(ocGuideGetData(g.get(), &d));
    return d;
}

// No Pairs sample, even at the ends of [0, 1), has density 0 (test_guide
// PairsWithoutMassAreLeftOut).
bool sampled_with_mass(oc::Guide const& g) {
    float constexpr top = oc::detail::one_minus_epsilon;
    for (float uy : {0.0f, top})
        for (float ux : {0.0f, top})
            if (!(oc::guide::sample(g.view(), 0, {0.5f, 0.5f}, {ux, uy}).density > 0.0f))
                return false;
    return true;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(uint8_t const* bytes, size_t size) {
    FuzzedDataProvider p(bytes, size);
    ocfuzz::Serial& s = ocfuzz::serial();
    s.start(p);

    // Weights NaN, negative or all 0, casters with no or non-finite bounds, any tile_res.
    bool const pairs = p.ConsumeBool();
    std::vector<OCEmitter> emitters(p.ConsumeIntegralInRange<uint32_t>(0, 8));
    std::vector<OCCaster> casters(pairs ? p.ConsumeIntegralInRange<uint32_t>(0, 8) : 0);
    for (OCEmitter& e : emitters)
        e = {p.ConsumeIntegral<uint32_t>(), p.ConsumeIntegral<uint32_t>()};
    for (OCCaster& c : casters)
        c = {p.ConsumeIntegral<uint32_t>(),
             {ocfuzz::any_float(p), ocfuzz::any_float(p), ocfuzz::any_float(p)},
             ocfuzz::any_float(p)};
    std::vector<float> weights(emitters.size() * (pairs ? casters.size() : 1));
    for (float& w : weights)
        w = ocfuzz::any_float(p);
    oc::GuideDesc const desc =
        pairs ? oc::GuideDesc::pairs(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                     casters.data(), static_cast<uint32_t>(casters.size()),
                                     weights.data(), p.ConsumeIntegral<uint32_t>())
              : oc::GuideDesc::power(emitters.data(), static_cast<uint32_t>(emitters.size()),
                                     weights.data());

    // A refused build leaves the guide empty, holding nothing (opencaustics.h:444-447).
    oc::Guide g(s.device);
    bool const built = g.build(desc);
    OCError const e = s.error();
    OCGuideData const d = data(g);
    // Weights finite and >= 0 (opencaustics.h:383-385), compared under DAZ as the build does.
    OC_FUZZ_CHECK(!built || std::all_of(weights.begin(), weights.end(),
                                        [](float w) { return std::isfinite(w) && w > -FLT_MIN; }));
    OC_FUZZ_CHECK(built ? e == OC_ERROR_NONE && (d.kind != OC_GUIDE_PAIRS || sampled_with_mass(g))
                        : (e == OC_ERROR_INVALID_ARGUMENT || e == OC_ERROR_OUT_OF_MEMORY) &&
                              d.n_pairs == 0 && d.n_lights == 0 && d.n_feedback == 0 &&
                              s.device.stat("memory.bytes") == 0.0);

    // Credits and added feedback sum exactly, stopping at 2^64 - 1 (opencaustics.h:425-427,
    // 453-458; guide.h quantize). Only a Pairs guide takes feedback, here twice, so that cells
    // from 2^63 stop.
    uint32_t const n = d.n_feedback;
    std::vector<uint64_t> want[2] = {std::vector<uint64_t>(n), std::vector<uint64_t>(n)};
    auto const add = [](uint64_t& x, uint64_t v) { x = x > UINT64_MAX - v ? UINT64_MAX : x + v; };
    for (uint32_t k = p.ConsumeIntegralInRange<uint32_t>(0, 16); k > 0; --k) {
        auto const c = p.ConsumeBool() ? oc::guide::Channel::Beam : oc::guide::Channel::Surface;
        uint32_t const id = p.ConsumeIntegralInRange<uint32_t>(0, n); // n is past the end
        float const w = ocfuzz::any_float(p);
        oc::guide::credit(g.feedback(), c, id, w);
        if (id < n)
            add(want[static_cast<int>(c)][id], oc::guide::quantize(w));
    }
    uint64_t const a = p.ConsumeIntegral<uint64_t>(), b = p.ConsumeIntegral<uint64_t>();
    std::vector<uint64_t> fixed(n);
    for (uint32_t i = 0; i < n; ++i)
        fixed[i] = a + b * i;
    auto const c = p.ConsumeBool() ? oc::guide::Channel::Beam : oc::guide::Channel::Surface;
    uint32_t const m = p.ConsumeBool() ? n : p.ConsumeIntegral<uint32_t>();
    bool const added = g.add_feedback(c, fixed.data(), m) && g.add_feedback(c, fixed.data(), m);
    OCError const fe = s.error();
    if (d.kind == OC_GUIDE_PAIRS) {
        OC_FUZZ_CHECK(added == (m == n) &&
                      fe == (added ? OC_ERROR_NONE : OC_ERROR_INVALID_ARGUMENT));
        for (uint32_t i = 0; added && i < n; ++i) {
            add(want[static_cast<int>(c)][i], fixed[i]);
            add(want[static_cast<int>(c)][i], fixed[i]);
        }
        OC_FUZZ_CHECK(!n ||
                      (!std::memcmp(d.feedback_surface, want[0].data(), n * sizeof(uint64_t)) &&
                       !std::memcmp(d.feedback_beam, want[1].data(), n * sizeof(uint64_t))));
    } else {
        OC_FUZZ_CHECK(!added && (fe == OC_ERROR_INVALID_OPERATION ||
                                 (m != n && fe == OC_ERROR_INVALID_ARGUMENT)));
    }

    // Before photon pass k >= 1 (opencaustics.h:448-450).
    uint32_t const pass = p.ConsumeIntegral<uint32_t>();
    bool const updated = g.update(pass);
    OC_FUZZ_CHECK(updated == (pass >= 1) &&
                  s.error() == (updated ? OC_ERROR_NONE : OC_ERROR_INVALID_ARGUMENT));
    OC_FUZZ_CHECK(!updated || d.kind != OC_GUIDE_PAIRS || sampled_with_mass(g));

    // What a guide stores, it loads, and stores again as it was; a load refused changes
    // nothing (opencaustics.h:462-468).
    std::vector<uint8_t> const blob = g.store();
    OC_FUZZ_CHECK(blob.empty() != built &&
                  s.error() == (built ? OC_ERROR_NONE : OC_ERROR_INVALID_OPERATION));
    if (built)
        OC_FUZZ_CHECK(g.load(blob) && s.error() == OC_ERROR_NONE && g.store() == blob);
    auto const load = [&](std::vector<uint8_t> const& state) {
        std::vector<uint8_t> const before = g.store();
        uint32_t const generation = data(g).generation;
        s.error();
        if (g.load(state)) {
            OC_FUZZ_CHECK(built && s.error() == OC_ERROR_NONE);
        } else {
            OCError const le = s.error();
            OC_FUZZ_CHECK(le == (built ? OC_ERROR_INVALID_ARGUMENT : OC_ERROR_INVALID_OPERATION));
            OC_FUZZ_CHECK(g.store() == before && data(g).generation == generation);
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
