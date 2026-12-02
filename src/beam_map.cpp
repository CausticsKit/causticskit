// STUB: implemented in M1's runtime step.
#include "beam_map.h"

OC_API_NAMESPACE_BEGIN

struct OCBeamMapImpl::State {};

OCBeamMapImpl::OCBeamMapImpl(OCDeviceImpl* d, OCBeamMapDesc const&) : Object(d), s_(new State) {}
OCBeamMapImpl::~OCBeamMapImpl() {
    delete s_;
}
void OCBeamMapImpl::build(OCPassImpl&, float) {
    throw oc::detail::Failure(OC_ERROR_UNSUPPORTED, "not implemented");
}
OCBeamMapData OCBeamMapImpl::data() const {
    return {};
}
void OCBeamMapImpl::gather(OCBeamQuery const&, OCBeamVisitFunction, void*) const {}

OC_API_NAMESPACE_END
