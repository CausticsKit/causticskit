// The emission guide: Power [Jen96] or CK20's pairs with visibility learning (mr-sanders
// caustic_guiding.cpp).
#pragma once

#include <opencaustics/guide.h>

#include <cstddef>
#include <cstdint>

#include "object.h"

OC_API_NAMESPACE_BEGIN

struct OCGuideImpl : oc::detail::Object {
    explicit OCGuideImpl(OCDeviceImpl* d);
    ~OCGuideImpl();

    // Empties the guide and bumps its generation: what every ocGuideBuild does first, so a
    // refused or failed build leaves it empty (the old guide's bytes freed for the new).
    void clear() noexcept;
    // Each throws a Failure on refusal; a failed build leaves the guide empty.
    void build(OCGuideDesc const& desc);
    void update(uint32_t pass);
    void reset();
    void add_feedback(OCChannel channel, uint64_t const* fixed, uint32_t n);
    OCGuideData data() const;
    std::size_t store(void* buffer, std::size_t size) const;
    void load(void const* buffer, std::size_t size);
    void debug_image(float* out, uint32_t* width, uint32_t* height) const;

  private:
    struct State;
    State* s_; // the implementation's, so this header stays light
    uint32_t generation_ = 0;
};

OC_API_NAMESPACE_END
