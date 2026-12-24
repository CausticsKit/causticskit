#include "gpu_accel.h"

#include <cstddef>
#include <cuda_runtime_api.h>
#include <string>

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

CUdeviceptr ptr(DeviceMemory const& m) {
    return reinterpret_cast<CUdeviceptr>(m.get());
}

// The OptiX build flags for the desc's quality (LOW, MEDIUM, HIGH) and compaction.
unsigned build_flags(MapDesc const& desc) {
    constexpr unsigned prefer[] = {OPTIX_BUILD_FLAG_PREFER_FAST_BUILD, OPTIX_BUILD_FLAG_NONE,
                                   OPTIX_BUILD_FLAG_PREFER_FAST_TRACE};
    return prefer[desc.build_quality] |
           (desc.compact ? unsigned{OPTIX_BUILD_FLAG_ALLOW_COMPACTION} : 0u);
}

// Copies x to device memory and waits: an asynchronous copy may read x after the call returns
// (CUDA Runtime API, API synchronization behavior).
template <class T> DeviceMemory copied(CSKDeviceImpl* d, T const& x, char const* what) {
    DeviceMemory m;
    m.upload(d, &x, sizeof(x), what);
    check_cuda(cudaStreamSynchronize(stream(*d->gpu)), "cudaStreamSynchronize");
    return m;
}

static_assert(sizeof(Instance) == sizeof(OptixInstance) &&
              offsetof(Instance, sbt_offset) == offsetof(OptixInstance, sbtOffset) &&
              offsetof(Instance, handle) == offsetof(OptixInstance, traversableHandle));

} // namespace

// The temp buffer is freed before the compacted structure is allocated, as in Cycles.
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
    } catch (Failure const& f) { // compaction is optional: the structure stays uncompacted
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

void BoxAccel::box_gas(CSKDeviceImpl* d, DeviceMemory const& boxes, uint32_t n,
                       MapDesc const& desc) {
    CUdeviceptr const aptr = ptr(boxes);
    unsigned const geometry_flags = desc.geometry_flags;
    OptixBuildInput gi{};
    gi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    gi.customPrimitiveArray.aabbBuffers = &aptr;
    gi.customPrimitiveArray.numPrimitives = n;
    gi.customPrimitiveArray.flags = &geometry_flags;
    gi.customPrimitiveArray.numSbtRecords = 1;
    gas_.build(d, gi, build_flags(desc));
}

// The boxes are freed once the GAS is built: a build keeps no reference to its inputs (OptiX
// Programming Guide, Acceleration structures).
void BoxAccel::build(CSKDeviceImpl* d, DeviceMemory boxes, uint32_t n, MapDesc const& desc) {
    reset();
    box_gas(d, boxes, n, desc);
    boxes.reset();
    if (desc.accel != CSK_GPU_ACCEL_IAS)
        return;
    OptixInstance rec{};
    rec.transform[0] = rec.transform[5] = rec.transform[10] = 1.0f;
    rec.sbtOffset = desc.sbt_offset;
    rec.visibilityMask = desc.visibility_mask;
    rec.traversableHandle = gas_.handle();
    instances(d, copied(d, rec, "an instance"), 1, desc);
}

// Not compacted: one box gains nothing from compaction.
OptixTraversableHandle BoxAccel::unit_box(CSKDeviceImpl* d, MapDesc const& desc) {
    reset();
    MapDesc u = desc;
    u.compact = false;
    box_gas(d, copied(d, OptixAabb{-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f}, "the unit box"), 1, u);
    return gas_.handle();
}

void BoxAccel::instances(CSKDeviceImpl* d, DeviceMemory records, uint32_t n, MapDesc const& desc) {
    OptixBuildInput ii{};
    ii.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    ii.instanceArray.instances = ptr(records);
    ii.instanceArray.numInstances = n;
    ias_.build(d, ii, build_flags(desc));
}

void GpuMap::check_capacity(Gpu const& g, MapDesc const& desc, char const* what, char const* item,
                            uint32_t n) {
    if (desc.accel != CSK_GPU_ACCEL_NONE && n > g.max_primitives_per_gas)
        throw Failure(CSK_ERROR_CAPACITY, std::string(what) + ": " + std::to_string(n) + " " +
                                              item + ", more than OptiX's GAS holds (" +
                                              std::to_string(g.max_primitives_per_gas) + ")");
}

void GpuMap::upload(CSKDeviceImpl* d, MapDesc const& desc, char const* what, char const* item,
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

void GpuMap::build(CSKDeviceImpl* d, MapDesc const& desc, char const* what, uint32_t n,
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
    if (n) // an empty map queued no copy to wait for
        check_cuda(cudaStreamSynchronize(stream(g)), "cudaStreamSynchronize");
}

} // namespace detail
CSK_NAMESPACE_END
