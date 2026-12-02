#include <opencaustics/opencaustics.hpp>

OC_NAMESPACE_USE

static_assert(sizeof(&oc_b::ocGetVersion) > 0, "copy b lives in oc_b");

int run_b() {
    oc::Device d(oc::DeviceDesc::defaults());
    return d && d.error() == OC_ERROR_NONE && ocGetVersion() == OC_VERSION ? 0 : 1;
}
