// The emission guide: Power [Jen96] or CK20's pairs with visibility learning [CK20 4-5].
#pragma once

#include <causticskit/guide.h>

#include <cstddef>
#include <cstdint>

#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// cskGuideBuild's checks and the arrays it makes from its desc: the pairs, or Power's powers, cdf,
// lights and flags.
struct GuideLists {
    explicit GuideLists(CSKDeviceImpl* d)
        : pairs(d), power(d), power_cdf(d), lights(d), infinite(d) {}

    // Throws a Failure on refusal.
    void build(CSKGuideDesc const& desc);
    // The table's size, not its arrays; no feedback.
    CSKGuideData data() const;

    CSKGuideKind kind = CSK_GUIDE_POWER;
    uint32_t n_emitters = 0, res = 0, cells = 0;
    // Pairs [CK20 4.1-4.2].
    Buffer<CSKGuidePair> pairs;
    // Power [Jen96]: the host's powers, their cdf, ids and infinite flags.
    Buffer<float> power, power_cdf;
    float power_int = 0.0f;
    Buffer<uint32_t> lights;
    Buffer<uint8_t> infinite;
};

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKGuideImpl : csk::detail::Object {
    explicit CSKGuideImpl(CSKDeviceImpl* d);
    ~CSKGuideImpl();

    // Empties the guide and bumps its generation: what every cskGuideBuild does first, so a
    // refused or failed build leaves it empty (the old guide's bytes freed for the new).
    void clear() noexcept;
    // Each throws a Failure on refusal; a failed build leaves the guide empty.
    void build(CSKGuideDesc const& desc);
    void update(uint32_t pass);
    void reset();
    void add_feedback(CSKChannel channel, void const* fixed, uint32_t n);
    CSKGuideData data() const;
    // A Pairs guide's every-pass visibility of `channel`, data().n_feedback cells [CK20 eq. 6].
    double const* visibility(CSKChannel channel) const;
    std::size_t store(void* buffer, std::size_t size) const;
    void load(void const* buffer, std::size_t size);
    void debug_image(float* out, uint32_t* width, uint32_t* height) const;

  private:
    struct State;
    State* s_; // the implementation's, so this header stays light
    uint32_t generation_ = 0;
};

CSK_API_NAMESPACE_END
