// The library's OptiX module through the host's function table (the tests' Pipeline,
// optix_harness.cpp): a GAS of custom primitives, no callables, so OptiX's default stack sizes
// hold.
#include "gpu_module.h"

#include <cuda_runtime_api.h>

#include "gpu_store.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// optix_pairs.cu's and optix_picks.cu's PTX (cmake/CausticsKitEmbed.cmake)
extern unsigned char const pairs_ptx[], picks_ptx[];
extern std::size_t const pairs_ptx_size, picks_ptx_size;

namespace {

// An SBT record: its header, no data.
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// optixModuleCreate, named optixModuleCreateFromPTX before OptiX 7.7.
template <class T>
OptixResult module_create(T const& t, OptixDeviceContext c, OptixModuleCompileOptions const& mo,
                          OptixPipelineCompileOptions const& po, Module::Layout const& l,
                          OptixModule& m) {
    auto const* const ptx = reinterpret_cast<char const*>(l.ptx);
    if constexpr (requires { t.optixModuleCreate; })
        return t.optixModuleCreate(c, &mo, &po, ptx, *l.ptx_size, nullptr, nullptr, &m);
    else
        return t.optixModuleCreateFromPTX(c, &mo, &po, ptx, *l.ptx_size, nullptr, nullptr, &m);
}

// The link options' debugLevel, a field before OptiX 7.7, whose 0 is no level before 7.4.
template <class L>
void link_debug_level([[maybe_unused]] L& lo, [[maybe_unused]] OptixCompileDebugLevel level) {
    if constexpr (requires { lo.debugLevel; })
        lo.debugLevel = level;
}

OptixFunctionTable const& table(CSKDeviceImpl const* d) {
    return *static_cast<OptixFunctionTable const*>(d->gpu->desc.optix_function_table);
}

CUdeviceptr ptr(DeviceMemory const& m) {
    return reinterpret_cast<CUdeviceptr>(m.get());
}

} // namespace

// The photon find: gather's pointer in two payload words, report's weight in one attribute. The
// PerQuery and beam finds: as many, since OptiX checks every program of the module against them
// (OPTIX_ERROR_INVALID_PAYLOAD_ACCESS). The pick: optix::pick's six words,
// photon_intersection_seen's two attributes.
Module::Layout const Module::kPairs{
    pairs_ptx, &pairs_ptx_size,   sizeof(PairParams),      2,
    1,         "__raygen__pairs", "__intersection__pairs", "__anyhit__pairs"};
Module::Layout const Module::kPairsByDeposit{pairs_ptx,
                                             &pairs_ptx_size,
                                             sizeof(PairParams),
                                             2,
                                             1,
                                             "__raygen__pairs_by_deposit",
                                             "__intersection__pairs_by_deposit",
                                             "__anyhit__pairs_by_deposit"};
Module::Layout const Module::kBeamPairs{
    pairs_ptx, &pairs_ptx_size,        sizeof(PairParams),           2,
    1,         "__raygen__beam_pairs", "__intersection__beam_pairs", "__anyhit__beam_pairs"};
Module::Layout const Module::kPicks{
    picks_ptx, &picks_ptx_size,  sizeof(PickParams),     6,
    2,         "__raygen__pick", "__intersection__pick", "__anyhit__pick"};

Module::Module(CSKDeviceImpl* d, Layout const& l) : device(d) {
    try {
        create(l);
    } catch (...) {
        destroy();
        throw;
    }
}

Module::~Module() {
    destroy();
}

template <class P> void Module::launch(P const& p, uint32_t n) {
    auto const s = stream(*device->gpu);
    check_cuda(store_params(static_cast<P*>(params.get()), p, s), "the launch params' store");
    check_optix(table(device),
                table(device).optixLaunch(pipeline, s, ptr(params), sizeof(p), &sbt, n, 1, 1),
                "optixLaunch");
}
template void Module::launch(PairParams const&, uint32_t);
template void Module::launch(PickParams const&, uint32_t);

void Module::create(Layout const& l) {
    auto const& t = table(device);
    auto const c = static_cast<OptixDeviceContext>(device->gpu->desc.optix_context);
    OptixModuleCompileOptions mo{};
    mo.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mo.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mo.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    po.numPayloadValues = static_cast<int>(l.payload);
    po.numAttributeValues = static_cast<int>(l.attributes);
    po.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    check_optix(t, module_create(t, c, mo, po, l, module), "optixModuleCreate");

    OptixProgramGroupDesc d[kGroups] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    d[0].raygen = {module, l.raygen};
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    d[1].miss = {module, "__miss__"};
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d[2].hitgroup.moduleIS = d[2].hitgroup.moduleAH = module;
    d[2].hitgroup.entryFunctionNameIS = l.intersection;
    d[2].hitgroup.entryFunctionNameAH = l.anyhit;
    OptixProgramGroupOptions go{};
    check_optix(t, t.optixProgramGroupCreate(c, d, kGroups, &go, nullptr, nullptr, groups),
                "optixProgramGroupCreate");
    OptixPipelineLinkOptions lo{};
    lo.maxTraceDepth = 1;
    link_debug_level(lo, mo.debugLevel);
    check_optix(t, t.optixPipelineCreate(c, &po, &lo, groups, kGroups, nullptr, nullptr, &pipeline),
                "optixPipelineCreate");

    Record r[kGroups];
    for (int i = 0; i < kGroups; ++i)
        check_optix(t, t.optixSbtRecordPackHeader(groups[i], &r[i]), "optixSbtRecordPackHeader");
    records.upload(device, r, sizeof(r), "the library's OptiX pipeline");
    // The copy from pageable memory may read `r` after the upload returns.
    check_cuda(cudaStreamSynchronize(stream(*device->gpu)), "cudaStreamSynchronize");
    params.allocate(device, l.params_bytes, 16, "the library's OptiX pipeline");
    sbt.raygenRecord = ptr(records);
    sbt.missRecordBase = ptr(records) + sizeof(Record);
    sbt.missRecordStrideInBytes = sizeof(Record);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = ptr(records) + 2 * sizeof(Record);
    sbt.hitgroupRecordStrideInBytes = sizeof(Record);
    sbt.hitgroupRecordCount = 1;
}

void Module::destroy() noexcept {
    try {
        Scope const s(*device->gpu, false);
        auto const& t = table(device);
        // OptiX does not promise that destroying a pipeline waits for its launches. An error
        // is consumed only if it is the wait's (DeviceMemory::reset).
        if (pipeline) {
            bool const clean = cudaPeekAtLastError() == cudaSuccess;
            if (cudaStreamSynchronize(stream(*device->gpu)) != cudaSuccess && clean)
                (void)cudaGetLastError();
            t.optixPipelineDestroy(pipeline);
        }
        for (OptixProgramGroup g : groups)
            if (g)
                t.optixProgramGroupDestroy(g);
        if (module)
            t.optixModuleDestroy(module);
    } catch (...) { // the driver could not switch contexts (DeviceMemory::reset)
    }
}

} // namespace detail
CSK_NAMESPACE_END
