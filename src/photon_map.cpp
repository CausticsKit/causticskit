// STUB: implemented in M1's runtime step.
#include "photon_map.h"

OC_API_NAMESPACE_BEGIN

void OCPhotonMapImpl::build(OCPassImpl&, OCRadiusDesc const&) {
    throw oc::detail::Failure(OC_ERROR_UNSUPPORTED, "not implemented");
}
OCPhotonMapData OCPhotonMapImpl::data() const {
    return {nullptr, nullptr, nullptr, 0, record_bytes_, generation_};
}
void OCPhotonMapImpl::gather(OCQuery const&, OCKernel, OCGatherFunction, void*) const {}
void OCPhotonMapImpl::clear() noexcept {}

OC_API_NAMESPACE_END
