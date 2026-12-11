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

struct CpuGuide;

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

// Each call throws a Failure; one the guide's device cannot do refuses (wrong_device).
struct CSKGuideImpl : csk::detail::Object {
    using Object::Object;

    // Empties the guide: every build's first step.
    virtual void clear() noexcept = 0;
    // A failed build leaves the guide empty.
    virtual void build(CSKGuideDesc const& desc) = 0;
    virtual void update(uint32_t pass) = 0;
    virtual void reset() = 0;
    virtual CSKGuideData data() const = 0;

    virtual void add_feedback(CSKChannel, void const*, uint32_t) {
        csk::detail::wrong_device("cskGuideAddFeedback");
    }
    virtual std::size_t store(void*, std::size_t) const {
        csk::detail::wrong_device("cskGuideStore");
    }
    virtual void load(void const*, std::size_t) { csk::detail::wrong_device("cskGuideLoad"); }
    virtual void debug_image(float*, uint32_t*, uint32_t*) const {
        csk::detail::wrong_device("cskGuideDebugImage");
    }
    virtual void upload(csk::detail::CpuGuide const&, uint32_t) {
        csk::detail::wrong_device("cskGuideUpload");
    }
    virtual void collect(csk::detail::CpuGuide&, uint32_t) {
        csk::detail::wrong_device("cskGuideCollect");
    }
    virtual void discard() { csk::detail::wrong_device("cskGuideDiscard"); }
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
    void add_feedback(CSKChannel channel, void const* fixed, uint32_t n) override;
    std::size_t store(void* buffer, std::size_t size) const override;
    void load(void const* buffer, std::size_t size) override;
    void debug_image(float* out, uint32_t* width, uint32_t* height) const override;
    // A Pairs guide's every-pass visibility of `channel`, data().n_feedback cells [CK20 eq. 6].
    double const* visibility(CSKChannel channel) const;

  private:
    struct State;
    State* s_; // the implementation's, so this header stays light
    uint32_t generation_ = 0;
};

} // namespace detail
CSK_NAMESPACE_END
