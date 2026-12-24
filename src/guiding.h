// The emission guide: Power [Jen96], or pairs with visibility learning [CK20 4-5].
#pragma once

#include <causticskit/guide.h>

#include <cstdint>
#include <memory>

#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// The checks of cskGuideBuild and the arrays it makes from the desc.
struct GuideLists {
    explicit GuideLists(CSKDeviceImpl* d)
        : pairs(d), power(d), power_cdf(d), lights(d), infinite(d) {}

    // Throws a Failure on refusal.
    void build(CSKGuideDesc const& desc);
    // Sets the size of the table but not its arrays, and no feedback.
    CSKGuideData data() const;

    CSKGuideKind kind = CSK_GUIDE_POWER;
    uint32_t n_emitters = 0, res = 0, cells = 0;
    // Pairs [CK20 4.1-4.2].
    Buffer<CSKGuidePair> pairs;
    // Power [Jen96]: the host's powers, their cdf, the light ids and the infinite flags.
    Buffer<float> power, power_cdf;
    float power_int = 0.0f;
    Buffer<uint32_t> lights;
    Buffer<uint8_t> infinite;
};

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

// The interface that the CPU and GPU guides share. Errors are thrown as a Failure.
struct CSKGuideImpl : csk::detail::Object {
    using Object::Object;

    // Empties the guide. Every build does this first.
    virtual void clear() noexcept = 0;
    // A failed build leaves the guide empty.
    virtual void build(CSKGuideDesc const& desc) = 0;
    virtual void update(uint32_t pass) = 0;
    virtual void reset() = 0;
    virtual CSKGuideData data() const = 0;
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

struct CpuGuide final : CSKGuideImpl {
    explicit CpuGuide(CSKDeviceImpl* d);
    ~CpuGuide() override;

    void clear() noexcept override;
    void build(CSKGuideDesc const& desc) override;
    void update(uint32_t pass) override;
    void reset() override;
    CSKGuideData data() const override;
    // Pairs: the visibility of `channel` over all passes [CK20 eq. 6], data().n_feedback cells.
    double const* visibility(CSKChannel channel) const;

  private:
    struct State;
    std::unique_ptr<State> s_; // keeps the implementation out of this header
    uint32_t generation_ = 0;
};

} // namespace detail
CSK_NAMESPACE_END
