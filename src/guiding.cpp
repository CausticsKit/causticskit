// STUB: implemented in M1's runtime step.
#include "guiding.h"

OC_API_NAMESPACE_BEGIN

struct OCGuideImpl::State {};

OCGuideImpl::OCGuideImpl(OCDeviceImpl* d) : Object(d), s_(new State) {}
OCGuideImpl::~OCGuideImpl() {
    delete s_;
}
void OCGuideImpl::build(OCGuideDesc const&) {
    throw oc::detail::Failure(OC_ERROR_UNSUPPORTED, "not implemented");
}
void OCGuideImpl::update(uint32_t) {}
void OCGuideImpl::reset() {}
void OCGuideImpl::add_feedback(OCChannel, uint64_t const*, uint32_t) {}
OCGuideData OCGuideImpl::data() const {
    return {};
}
std::size_t OCGuideImpl::store(void*, std::size_t) const {
    return 0;
}
void OCGuideImpl::load(void const*, std::size_t) {}
void OCGuideImpl::debug_image(float*, uint32_t*, uint32_t*) const {}

OC_API_NAMESPACE_END
