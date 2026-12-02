#include <opencaustics/opencaustics.hpp>

OC_NAMESPACE_USE

static_assert(sizeof(&oc_a::ocGetVersion) > 0, "copy a lives in oc_a");

int run_a() {
    oc::Device d(oc::DeviceDesc::defaults());
    return d && d.error() == OC_ERROR_NONE && ocGetVersion() == OC_VERSION ? 0 : 1;
}
