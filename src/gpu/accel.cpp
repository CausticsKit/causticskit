#include "accel.h"

#include <cuda_runtime_api.h>
#include <string>

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

CUdeviceptr ptr(DeviceMemory const& m) {
    return reinterpret_cast<CUdeviceptr>(m.get());
}

} // namespace

// mr-sanders Accel::build (gpu/accel.cpp:8-50), but for three things. The build preference and
// compaction are the desc's (PREFER_FAST_BUILD and always compacted in mr-sanders), and the temp
// buffer is freed before the compacted one is allocated (Cycles; plan-m3 graft 9), so the peak is
// max(temp + output, output + compacted).
void Accel::build(CSKDeviceImpl* d, OptixBuildInput const& input, unsigned flags) {
    reset();
    Gpu const& g = *d->gpu;
    auto const& t = *static_cast<OptixFunctionTable const*>(g.desc.optix_function_table);
    auto const optix = static_cast<OptixDeviceContext>(g.desc.optix_context);
    auto const stream = static_cast<CUstream>(g.desc.stream);

    bool const compact = flags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    OptixAccelBuildOptions opts{};
    opts.buildFlags = flags;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    check_optix(t, t.optixAccelComputeMemoryUsage(optix, &opts, &input, 1, &sizes),
                "optixAccelComputeMemoryUsage");

    DeviceMemory temp, built, compacted_size;
    temp.allocate(d, sizes.tempSizeInBytes, OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT,
                  "an acceleration structure's build");
    built.allocate(d, sizes.outputSizeInBytes, OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT,
                   "an acceleration structure");
    if (compact)
        compacted_size.allocate(d, sizeof(std::size_t), 8, "an acceleration structure's size");

    OptixAccelEmitDesc emit{};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = ptr(compacted_size);
    check_optix(t,
                t.optixAccelBuild(optix, stream, &opts, &input, 1, ptr(temp), temp.bytes(),
                                  ptr(built), built.bytes(), &handle_, compact ? &emit : nullptr,
                                  compact ? 1u : 0u),
                "optixAccelBuild");
    // From here `storage_` owns whatever `handle_` points at.
    storage_ = std::move(built);

    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    if (!compact)
        return;
    std::size_t compacted = 0;
    read_back(d, &compacted, compacted_size.get(), sizeof(compacted));
    temp.reset();
    compacted_size.reset();
    if (compacted >= storage_.bytes())
        return;
    DeviceMemory small;
    try {
        small.allocate(d, compacted, OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT,
                       "a compacted acceleration structure");
    } catch (Failure const& f) { // mr-sanders keeps the structure uncompacted
        if (f.code != CSK_ERROR_OUT_OF_MEMORY)
            throw;
        d->warn(f.code, f.what());
        return;
    }
    check_optix(t, t.optixAccelCompact(optix, stream, handle_, ptr(small), small.bytes(), &handle_),
                "optixAccelCompact");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    storage_ = std::move(small);
}

// mr-sanders BoxAccel::build (gpu/accel.cpp:52-77) and the inputs of custom_input and
// instance_input (gpu/accel.h:22-44). The boxes are freed once the GAS is built: a build keeps
// no reference to its inputs (OptiX Programming Guide, "Acceleration structures").
void BoxAccel::build(CSKDeviceImpl* d, DeviceMemory boxes, uint32_t n, CSKGpuMapDesc const& desc) {
    reset();
    // The desc's quality, LOW to HIGH.
    constexpr unsigned prefer[] = {OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, OPTIX_BUILD_FLAG_NONE,
                                   OPTIX_BUILD_FLAG_PREFER_FAST_TRACE};
    unsigned const flags = prefer[desc.build_quality] |
                           (desc.compact ? unsigned{OPTIX_BUILD_FLAG_ALLOW_COMPACTION} : 0u);
    CUdeviceptr const aptr = ptr(boxes);
    unsigned const geometry_flags = desc.geometry_flags;
    OptixBuildInput gi{};
    gi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    gi.customPrimitiveArray.aabbBuffers = &aptr;
    gi.customPrimitiveArray.numPrimitives = n;
    gi.customPrimitiveArray.flags = &geometry_flags;
    gi.customPrimitiveArray.numSbtRecords = 1;
    gas_.build(d, gi, flags);
    boxes.reset();
    if (desc.accel != CSK_GPU_ACCEL_IAS)
        return;

    OptixInstance rec{};
    rec.transform[0] = rec.transform[5] = rec.transform[10] = 1.0f;
    rec.sbtOffset = desc.sbt_offset;
    rec.visibilityMask = desc.visibility_mask;
    rec.traversableHandle = gas_.handle();
    DeviceMemory d_rec;
    d_rec.allocate(d, sizeof(rec), OPTIX_INSTANCE_BYTE_ALIGNMENT, "an instance");
    auto const stream = static_cast<cudaStream_t>(d->gpu->desc.stream);
    check_cuda(cudaMemcpyAsync(d_rec.get(), &rec, sizeof(rec), cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync");
    // A copy from pageable memory may read `rec` after it returns (CUDA's API synchronization
    // behavior), and the structure's build may throw before any wait.
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    OptixBuildInput ii{};
    ii.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    ii.instanceArray.instances = ptr(d_rec);
    ii.instanceArray.numInstances = 1;
    ias_.build(d, ii, flags);
}

void GpuMap::check_capacity(Gpu const& g, CSKGpuMapDesc const& desc, char const* what,
                            char const* item, uint32_t n) {
    if (desc.accel != CSK_GPU_ACCEL_NONE && n > g.max_primitives_per_gas)
        throw Failure(CSK_ERROR_CAPACITY, std::string(what) + ": " + std::to_string(n) + " " +
                                              item + ", more than OptiX's GAS holds (" +
                                              std::to_string(g.max_primitives_per_gas) + ")");
}

// mr-sanders AoPool::upload_caustics and upload_beams (path_pool.cpp:670-693, 903-925) after
// their generation checks, less their interleave (the device reads the library's arrays) and
// their host-side boxes.
void GpuMap::upload(CSKDeviceImpl* d, CSKGpuMapDesc const& desc, char const* what, char const* item,
                    void const* from, std::size_t item_bytes, void const* records_from,
                    uint32_t record_bytes, void const* times_from, uint32_t n, Boxes boxes) {
    std::string const w = std::string(what) + ": ";
    try {
        check_capacity(*d->gpu, desc, what, item, n);
        items.upload(d, from, n * item_bytes, (w + item).c_str());
        records.upload(d, records_from, std::size_t{n} * record_bytes, (w + "records").c_str());
        times.upload(d, times_from, times_from ? n * sizeof(PhotonTime) : 0, (w + "times").c_str());
        build(d, desc, what, n, boxes);
    } catch (...) {
        drain(d);
        reset();
        throw;
    }
}

void GpuMap::build(CSKDeviceImpl* d, CSKGpuMapDesc const& desc, char const* what, uint32_t n,
                   Boxes boxes) {
    Gpu const& g = *d->gpu;
    if (desc.accel != CSK_GPU_ACCEL_NONE && n) {
        std::string const box = std::string(what) + ": boxes";
        DeviceMemory b;
        b.allocate(d, n * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT, box.c_str());
        static_assert(sizeof(Box) == sizeof(OptixAabb));
        check_cuda(boxes(items.get(), n, static_cast<Box*>(b.get()), g.desc.stream), box.c_str());
        accel.build(d, std::move(b), n, desc);
    }
    if (n) // critic G9: only a call that copies waits
        check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(g.desc.stream)),
                   "cudaStreamSynchronize");
}

} // namespace detail
CSK_NAMESPACE_END
