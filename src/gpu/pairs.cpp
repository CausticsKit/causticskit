// cskGpuPhotonMapFindPairs (oc-work GN8m's B3): every (query, deposit) pair csk::gather visits,
// appended to a buffer the host's kernels read, by the kd walk or the library's OptiX module.
#include "pairs.h"

#include <algorithm>
#include <atomic>
#include <cuda_runtime_api.h>
#include <limits>

#include "../run_passes.h"
#include "accel.h"
#include "pairs_module.h"
#include "store.h"

CSK_NAMESPACE_BEGIN
namespace detail {
// optix_pairs.cu's PTX (cmake/CausticsKitEmbed.cmake)
extern unsigned char const pairs_ptx[];
extern std::size_t const pairs_ptx_size;
} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

using csk::detail::check_cuda;
using csk::detail::check_optix;
using csk::detail::DeviceMemory;
using csk::detail::Failure;
using csk::detail::stream;

namespace {

constexpr std::size_t kPairBytes = 2 * sizeof(uint32_t);

// An SBT record: its header, no data.
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// optixModuleCreate, named optixModuleCreateFromPTX before OptiX 7.7.
template <class T>
OptixResult module_create(T const& t, OptixDeviceContext c, OptixModuleCompileOptions const& mo,
                          OptixPipelineCompileOptions const& po, OptixModule& m) {
    auto const* const ptx = reinterpret_cast<char const*>(csk::detail::pairs_ptx);
    if constexpr (requires { t.optixModuleCreate; })
        return t.optixModuleCreate(c, &mo, &po, ptx, csk::detail::pairs_ptx_size, nullptr, nullptr,
                                   &m);
    else
        return t.optixModuleCreateFromPTX(c, &mo, &po, ptx, csk::detail::pairs_ptx_size, nullptr,
                                          nullptr, &m);
}

// The link options' debugLevel, a field before OptiX 7.7, whose 0 is no level before 7.4.
template <class L>
void link_debug_level([[maybe_unused]] L& lo, [[maybe_unused]] OptixCompileDebugLevel level) {
    if constexpr (requires { lo.debugLevel; })
        lo.debugLevel = level;
}

csk::detail::QueryArrays query_arrays(CSKGpuQueries const& q) {
    csk::detail::QueryArrays a{};
    a.x = reinterpret_cast<unsigned char const*>(q.x);
    a.r = reinterpret_cast<unsigned char const*>(q.r);
    a.time = reinterpret_cast<unsigned char const*>(q.time);
    a.x_stride = q.x_stride ? q.x_stride : uint32_t{3 * sizeof(float)};
    a.r_stride = q.r_stride ? q.r_stride : uint32_t{sizeof(float)};
    a.time_stride = q.time_stride ? q.time_stride : uint32_t{sizeof(float)};
    return a;
}

} // namespace

// One raygen, miss and hit group over optix_pairs.cu (the tests' Pipeline, optix_harness.cpp),
// through the host's function table. A GAS of custom primitives, two payload words (gather's
// pointer) and one attribute (report's weight), no callables: OptiX's default stack sizes hold.
struct CSKGpuPairsImpl::Pipeline {
    explicit Pipeline(CSKDeviceImpl* d) : device(d) {
        try {
            create();
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~Pipeline() { destroy(); }

    // Queues the batch's search on the device's stream, which must be waited for before the
    // next launch: the copy from pageable memory may read `host` after it returns.
    void launch(csk::detail::PairParams const& p, uint32_t n) {
        auto const s = stream(*device->gpu);
        host = p;
        check_cuda(cudaMemcpyAsync(params.get(), &host, sizeof(host), cudaMemcpyHostToDevice, s),
                   "cudaMemcpyAsync");
        check_optix(table(),
                    table().optixLaunch(pipeline, s, ptr(params), sizeof(host), &sbt, n, 1, 1),
                    "optixLaunch");
    }

  private:
    OptixFunctionTable const& table() const {
        return *static_cast<OptixFunctionTable const*>(device->gpu->desc.optix_function_table);
    }
    static CUdeviceptr ptr(DeviceMemory const& m) { return reinterpret_cast<CUdeviceptr>(m.get()); }

    void create() {
        auto const& t = table();
        auto const c = static_cast<OptixDeviceContext>(device->gpu->desc.optix_context);
        OptixModuleCompileOptions mo{};
        mo.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
        mo.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        mo.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions po{};
        po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        po.numPayloadValues = 2;
        po.numAttributeValues = 1;
        po.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        po.pipelineLaunchParamsVariableName = "params";
        po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
        check_optix(t, module_create(t, c, mo, po, module), "optixModuleCreate");

        OptixProgramGroupDesc d[3] = {};
        d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        d[0].raygen = {module, "__raygen__pairs"};
        d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        d[1].miss = {module, "__miss__pairs"};
        d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        d[2].hitgroup.moduleAH = module;
        d[2].hitgroup.entryFunctionNameAH = "__anyhit__pairs";
        d[2].hitgroup.moduleIS = module;
        d[2].hitgroup.entryFunctionNameIS = "__intersection__pairs";
        OptixProgramGroupOptions go{};
        check_optix(t, t.optixProgramGroupCreate(c, d, 3, &go, nullptr, nullptr, groups),
                    "optixProgramGroupCreate");
        OptixPipelineLinkOptions lo{};
        lo.maxTraceDepth = 1;
        link_debug_level(lo, mo.debugLevel);
        check_optix(t, t.optixPipelineCreate(c, &po, &lo, groups, 3, nullptr, nullptr, &pipeline),
                    "optixPipelineCreate");

        Record r[3];
        for (int i = 0; i < 3; ++i)
            check_optix(t, t.optixSbtRecordPackHeader(groups[i], &r[i]),
                        "optixSbtRecordPackHeader");
        records.upload(device, r, sizeof(r), "the GPU pairs' pipeline");
        // The copy from pageable memory may read `r` after the upload returns.
        check_cuda(cudaStreamSynchronize(stream(*device->gpu)), "cudaStreamSynchronize");
        params.allocate(device, sizeof(csk::detail::PairParams), alignof(csk::detail::PairParams),
                        "the GPU pairs' pipeline");
        sbt.raygenRecord = ptr(records);
        sbt.missRecordBase = ptr(records) + sizeof(Record);
        sbt.missRecordStrideInBytes = sizeof(Record);
        sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = ptr(records) + 2 * sizeof(Record);
        sbt.hitgroupRecordStrideInBytes = sizeof(Record);
        sbt.hitgroupRecordCount = 1;
    }

    void destroy() noexcept {
        try {
            csk::detail::Scope const s(*device->gpu, false);
            auto const& t = table();
            if (pipeline)
                t.optixPipelineDestroy(pipeline);
            for (OptixProgramGroup g : groups)
                if (g)
                    t.optixProgramGroupDestroy(g);
            if (module)
                t.optixModuleDestroy(module);
        } catch (...) { // the driver could not switch contexts (DeviceMemory::reset)
        }
    }

    CSKDeviceImpl* const device;
    OptixModule module = nullptr;
    OptixProgramGroup groups[3] = {};
    OptixPipeline pipeline = nullptr;
    DeviceMemory records, params;
    OptixShaderBindingTable sbt{};
    csk::detail::PairParams host{};
};

CSKGpuPairsImpl::CSKGpuPairsImpl(CSKDeviceImpl* d, uint32_t capacity) : Object(d) {
    csk::detail::Scope const s(*d->gpu);
    counter_.allocate(device, sizeof(unsigned long long), sizeof(unsigned long long),
                      "a GPU pairs' count");
    if (capacity) {
        pairs_.allocate(device, capacity * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
        capacity_ = capacity;
    }
}

CSKGpuPairsImpl::~CSKGpuPairsImpl() = default;

void CSKGpuPairsImpl::grow(uint64_t n) {
    constexpr uint64_t kMost = std::numeric_limits<uint32_t>::max();
    if (n > kMost)
        throw Failure(CSK_ERROR_CAPACITY, "cskGpuPhotonMapFindPairs: a batch of more than 2^32 - 1 "
                                          "pairs");
    // At least doubling, as cskGpuBeamsCompact grows its slots, so that a count a little
    // above the last one's is not searched twice every time. The old buffer is kept until the
    // new one is had, for the halved batch a refusal leads to.
    uint64_t const doubled = (std::min)((std::max)(n, 2 * capacity_), kMost);
    DeviceMemory bigger;
    uint64_t size = doubled;
    try {
        bigger.allocate(device, size * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
    } catch (Failure const& f) {
        if (doubled == n || f.code != CSK_ERROR_OUT_OF_MEMORY)
            throw;
        size = n;
        bigger.allocate(device, size * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
    }
    pairs_ = std::move(bigger);
    capacity_ = size;
}

void CSKGpuPairsImpl::find(CSKGpuPhotonMapImpl const& map, CSKGpuQueries const& q,
                           CSKPhotonRangeFunction use, void* user) {
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    // Each pair once: its deposit's any-hit runs, and once (optix_programs.h).
    unsigned const flags = map.desc().geometry_flags;
    if (!walk && ((flags & OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT) ||
                  !(flags & OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL)))
        throw Failure(CSK_ERROR_UNSUPPORTED, "cskGpuPhotonMapFindPairs: a map whose geometry flags "
                                             "skip its any-hit or may call it twice");
    count_ = 0;
    CSKGpuPhotonMapData const m = map.data();
    csk::detail::QueryArrays const queries = query_arrays(q);
    if (!walk && m.count && !pipeline_)
        pipeline_ = std::make_unique<Pipeline>(device);

    // The pairs of queries [first, last), searched while the buffer is too small for them.
    auto const search = [&](uint64_t first, uint64_t last) {
        csk::detail::Scope const back(*device->gpu); // the context use may have changed
        auto const s = stream(*device->gpu);
        auto* const counter = static_cast<unsigned long long*>(counter_.get());
        auto const n = static_cast<uint32_t>(last - first);
        unsigned long long found = 0;
        for (;;) {
            if (m.count) {
                check_cuda(cudaMemsetAsync(counter, 0, sizeof(*counter), s), "cudaMemsetAsync");
                csk::detail::PairSink const sink{static_cast<uint32_t*>(pairs_.get()), counter,
                                                 capacity_};
                if (walk) {
                    csk::PhotonMapView<unsigned char> const v{
                        reinterpret_cast<csk::PhotonNode const*>(m.nodes),
                        static_cast<unsigned char const*>(m.records),
                        reinterpret_cast<csk::PhotonTime const*>(m.times),
                        m.count,
                        {m.lo[0], m.lo[1], m.lo[2]},
                        {m.hi[0], m.hi[1], m.hi[2]}};
                    check_cuda(csk::detail::find_pairs_kd(v, queries, static_cast<uint32_t>(first),
                                                          n, sink, s),
                               "cskGpuPhotonMapFindPairs: the kd walk");
                } else {
                    auto const pitch = static_cast<uint32_t>(map.pitch());
                    csk::detail::NodeMap const nodes{
                        static_cast<unsigned char const*>(m.photons),
                        reinterpret_cast<csk::PhotonTime const*>(m.times),
                        map.gas(),
                        m.count,
                        pitch,
                        pitch - static_cast<uint32_t>(sizeof(csk::PhotonNode))};
                    pipeline_->launch({nodes, queries, sink, static_cast<uint32_t>(first)}, n);
                }
                csk::detail::read_back(device, &found, counter, sizeof(found));
            }
            if (found <= capacity_)
                break;
            grow(found);
        }
        count_ = static_cast<uint32_t>(found);
    };
    // run_passes' loop: a search out of room is retried over the batch's first half.
    uint64_t first = 0, last = 0;
    std::atomic<bool> retrying{false}; // read by no trace here
    // An OptiX launch has at most 2^30 indices (Programming Guide, Limits).
    if (!walk)
        run_ = (std::min)(run_, uint64_t{1} << 30);
    try {
        csk::detail::run_passes(
            *device, run_, retrying, true, q.count, [&] { count_ = 0; },
            [&](uint64_t a, uint64_t b) {
                first = a;
                last = b;
            },
            [&] { search(first, last); },
            [&](uint64_t a, uint64_t b) {
                if (count_)
                    use(user, a, b);
            });
    } catch (...) {
        csk::detail::drain(device);
        count_ = 0;
        throw;
    }
}

CSK_API_NAMESPACE_END
