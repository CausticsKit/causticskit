// OpenCaustics GPU runtime: header-only C++ RAII over opencaustics_gpu.h. A host that includes
// OptiX 9's headers (<optix.h>) before this one gets gpu::DeviceDesc with its function table,
// OPTIX_FUNCTION_TABLE_SYMBOL; an earlier SDK's host sets its g_optixFunctionTable itself.
#pragma once

#include <opencaustics/opencaustics.hpp>
#include <opencaustics/opencaustics_gpu.h>

#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
// optix_stubs.h's declaration of the table the host defines (optix_function_table_definition.h).
extern "C" OptixFunctionTable OPTIX_FUNCTION_TABLE_SYMBOL;
#define OC_GPU_DESC_NAMESPACE OPTIX_CONCATENATE_ABI_VERSION(optix_abi, OPTIX_ABI_VERSION)
#else
#define OC_GPU_DESC_NAMESPACE no_optix
#endif

OC_NAMESPACE_BEGIN
namespace gpu {

// What DeviceDesc fills depends on the headers included before this one, so each variant has a
// name of its own: translation units that differ define no entity two ways [basic.def.odr].
inline namespace OC_GPU_DESC_NAMESPACE {
struct DeviceDesc : OCGpuDeviceDesc {
    DeviceDesc() {
        ocGpuDeviceDescInit(this);
#if defined(OPTIX_FUNCTION_TABLE_SYMBOL)
        optix_function_table = &OPTIX_FUNCTION_TABLE_SYMBOL;
        optix_abi_version = OPTIX_ABI_VERSION;
#endif
    }
};
} // namespace OC_GPU_DESC_NAMESPACE

// An oc::Device for GPU objects, with a CPU parent or none.
class Device : public oc::Device {
  public:
    Device() = default;
    explicit Device(OCGpuDeviceDesc const& d) : oc::Device(ocNewGpuDevice(nullptr, &d)) {}
    Device(oc::Device const& parent, OCGpuDeviceDesc const& d)
        : oc::Device(ocNewGpuDevice(parent.get(), &d)) {}
};

} // namespace gpu
OC_NAMESPACE_END

#undef OC_GPU_DESC_NAMESPACE
