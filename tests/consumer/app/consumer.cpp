#include <opencaustics/opencaustics.hpp>

#include <cstdio>
#include <string>

OC_NAMESPACE_USE

int main() {
    oc::Device d(oc::DeviceDesc::defaults());
    if (!d || d.error() != OC_ERROR_NONE || ocGetVersion() != OC_VERSION)
        return 1;
    oc::Device copy = d; // ocRetainDevice
    if (copy.supports("no such feature") || copy.stat("memory.bytes") != 0.0)
        return 1;
    oc::DeviceDesc bad;
    bad.view_version = OC_VIEW_VERSION + 1;
    std::string m;
    if (oc::Device(bad) || oc::Device().error(&m) != OC_ERROR_VERSION_MISMATCH)
        return 1;
    std::printf("OpenCaustics %s\n", ocGetVersionString());
    return 0;
}
