// STUB: implemented in M1's runtime step.
#include "pass.h"

OC_API_NAMESPACE_BEGIN

OCPassImpl::OCPassImpl(OCDeviceImpl* d, OCPassDesc const& dd)
    : Object(d), desc(dd),
      header_bytes(dd.kind == OC_PASS_BEAMS ? sizeof(OCBeamHeader) : sizeof(OCPhotonHeader)) {}

bool OCPassImpl::append(uint32_t, void const*, void const*, OCPhotonTime const*, uint32_t) {
    throw oc::detail::Failure(OC_ERROR_UNSUPPORTED, "not implemented");
}

oc::detail::Joined OCPassImpl::take() {
    throw oc::detail::Failure(OC_ERROR_UNSUPPORTED, "not implemented");
}

void OCPassImpl::fail(oc::detail::Failure const& f) {
    failure_code_ = f.code;
}

OC_API_NAMESPACE_END
