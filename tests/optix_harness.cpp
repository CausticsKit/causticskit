// The OptiX test harness (optix_harness.h). The pipeline is created as in the OptiX Programming
// Guide (6). This file also defines the OptiX function table of the test binary.
#include "optix_harness.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <string>

#include "gpu_devices.h"

namespace csktest {

namespace {

bool env(char const* name) {
    char const* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

std::string driver() {
    std::ifstream in("/proc/driver/nvidia/version");
    std::string line;
    return std::getline(in, line) ? line : "driver unknown";
}

bool ok(OptixResult r, char const* call, char const* log = "") {
    if (r == OPTIX_SUCCESS)
        return true;
    ADD_FAILURE() << call << ": " << optixGetErrorName(r) << " " << log;
    return false;
}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

} // namespace

OptixCompileOptimizationLevel optimization_level() {
    return env("CSK_OPTIX_LEVEL_0") ? OPTIX_COMPILE_OPTIMIZATION_LEVEL_0
                                    : OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
}

void OptixTest::SetUp() {
    if (cuda_devices() == 0)
        GTEST_SKIP() << "no CUDA device";
    std::string const d = driver();
    char const* const opt =
        optimization_level() == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 ? "0" : "default";
    validation_ = env("CSK_OPTIX_VALIDATION");
    std::printf("%s\nOptiX level %s, validation %s\n", d.c_str(), opt, validation_ ? "on" : "off");
    RecordProperty("driver", d);
    RecordProperty("optix_level", opt);
    RecordProperty("optix_validation", validation_ ? "on" : "off");
    ASSERT_TRUE(ok(optixInit(), "optixInit"));
    context = on(0);
    ASSERT_TRUE(context);
}

OptixDeviceContext OptixTest::on(int device) {
    EXPECT_EQ(cudaSetDevice(device), cudaSuccess);
    OptixDeviceContext& c = contexts_[device];
    if (c)
        return c;
    EXPECT_EQ(cudaFree(nullptr), cudaSuccess);
    OptixDeviceContextOptions o{};
    o.logCallbackFunction = [](unsigned level, char const* tag, char const* message, void* t) {
        std::fprintf(stderr, "optix [%u][%s] %s\n", level, tag, message);
        if (level <= 2)
            ++static_cast<OptixTest*>(t)->log_errors;
    };
    o.logCallbackData = this;
    o.logCallbackLevel = 3;
    if (validation_)
        o.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
    ok(optixDeviceContextCreate(nullptr, &o, &c), "optixDeviceContextCreate");
    return c;
}

void OptixTest::TearDown() {
    if (contexts_.empty()) // SetUp failed, or no device (which leaves a sticky CUDA error)
        return;
    for (auto const& c : contexts_)
        if (c.second) {
            EXPECT_TRUE(ok(optixDeviceContextDestroy(c.second), "optixDeviceContextDestroy"));
        }
    EXPECT_EQ(log_errors.load(), 0) << "OptiX logged errors";
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

Pipeline::Pipeline(OptixDeviceContext context, Programs const& p,
                   OptixCompileOptimizationLevel level) {
    // Level 0 gets the settings of a debug build.
    OptixModuleCompileOptions mo{};
    mo.optLevel = level;
    mo.debugLevel = level == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 ? OPTIX_COMPILE_DEBUG_LEVEL_FULL
                                                                : OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    mo.maxRegisterCount = 255;
    OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    po.numPayloadValues = static_cast<int>(p.payload);
    po.numAttributeValues = 2;
    po.exceptionFlags = level == OPTIX_COMPILE_OPTIMIZATION_LEVEL_0
                            ? OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW | OPTIX_EXCEPTION_FLAG_TRACE_DEPTH
                            : OPTIX_EXCEPTION_FLAG_NONE;
    po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[4096];
    std::size_t size = sizeof(log);
    for (char const* file : p.modules) {
        std::ifstream in(file, std::ios::binary);
        std::string const code{std::istreambuf_iterator<char>(in), {}};
        if (code.empty()) {
            ADD_FAILURE() << "no module at " << file;
            return;
        }
        OptixModule m = nullptr;
        size = sizeof(log);
        if (!ok(optixModuleCreate(context, &mo, &po, code.data(), code.size(), log, &size, &m),
                file, log))
            return;
        modules_.push_back(m);
    }

    std::vector<OptixProgramGroupDesc> d;
    auto const module = [&](Entry e) {
        return e.module < 0 ? nullptr : modules_.at(static_cast<std::size_t>(e.module));
    };
    auto const add = [&](OptixProgramGroupKind kind) -> OptixProgramGroupDesc& {
        d.emplace_back().kind = kind;
        return d.back();
    };
    add(OPTIX_PROGRAM_GROUP_KIND_RAYGEN).raygen = {module(p.raygen), p.raygen.name};
    for (Entry e : p.miss)
        add(OPTIX_PROGRAM_GROUP_KIND_MISS).miss = {module(e), e.name};
    for (HitGroup const& h : p.hit)
        add(OPTIX_PROGRAM_GROUP_KIND_HITGROUP).hitgroup = {module(h.ch), h.ch.name,    module(h.ah),
                                                           h.ah.name,    module(h.is), h.is.name};
    OptixProgramGroupOptions go{};
    groups_.resize(d.size());
    size = sizeof(log);
    if (!ok(optixProgramGroupCreate(context, d.data(), static_cast<unsigned>(d.size()), &go, log,
                                    &size, groups_.data()),
            "optixProgramGroupCreate", log)) {
        groups_.clear();
        return;
    }
    OptixPipelineLinkOptions lo{};
    lo.maxTraceDepth = p.trace_depth;
    size = sizeof(log);
    // With no callables, OptiX's default stack sizes are enough (optixPipelineSetStackSize).
    if (!ok(optixPipelineCreate(context, &po, &lo, groups_.data(),
                                static_cast<unsigned>(groups_.size()), log, &size, &pipeline_),
            "optixPipelineCreate", log))
        return;

    std::vector<Record> r(groups_.size());
    for (std::size_t i = 0; i < r.size(); ++i)
        ok(optixSbtRecordPackHeader(groups_[i], &r[i]), "optixSbtRecordPackHeader");
    EXPECT_EQ(cudaMalloc(&records_, r.size() * sizeof(Record)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(records_, r.data(), r.size() * sizeof(Record), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto const at = [&](std::size_t i) {
        return reinterpret_cast<CUdeviceptr>(records_) + i * sizeof(Record);
    };
    sbt_.raygenRecord = at(0);
    sbt_.missRecordBase = at(1);
    sbt_.missRecordStrideInBytes = sizeof(Record);
    sbt_.missRecordCount = static_cast<unsigned>(p.miss.size());
    sbt_.hitgroupRecordBase = at(1 + p.miss.size());
    sbt_.hitgroupRecordStrideInBytes = sizeof(Record);
    sbt_.hitgroupRecordCount = static_cast<unsigned>(p.hit.size());
}

Pipeline::~Pipeline() {
    EXPECT_EQ(cudaFree(records_), cudaSuccess);
    if (pipeline_)
        ok(optixPipelineDestroy(pipeline_), "optixPipelineDestroy");
    for (OptixProgramGroup g : groups_)
        ok(optixProgramGroupDestroy(g), "optixProgramGroupDestroy");
    for (OptixModule m : modules_)
        ok(optixModuleDestroy(m), "optixModuleDestroy");
}

void Pipeline::launch(void const* params, std::size_t bytes, unsigned width,
                      unsigned height) const {
    ASSERT_TRUE(pipeline_);
    DeviceArray<char> const p(bytes);
    ASSERT_EQ(cudaMemcpy(p.get(), params, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_TRUE(ok(optixLaunch(pipeline_, nullptr, reinterpret_cast<CUdeviceptr>(p.get()), bytes,
                               &sbt_, width, height, 1),
                   "optixLaunch"));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

Gas::Gas(OptixDeviceContext context, std::vector<OptixAabb> const& boxes) {
    DeviceArray<OptixAabb> const a(boxes);
    CUdeviceptr const aabbs = reinterpret_cast<CUdeviceptr>(a.get());
    unsigned const flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    OptixBuildInput in{};
    in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    in.customPrimitiveArray.aabbBuffers = &aabbs;
    in.customPrimitiveArray.numPrimitives = static_cast<unsigned>(boxes.size());
    in.customPrimitiveArray.flags = &flags;
    in.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions o{};
    o.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes s{};
    if (!ok(optixAccelComputeMemoryUsage(context, &o, &in, 1, &s), "optixAccelComputeMemoryUsage"))
        return;
    DeviceArray<char> const temp(s.tempSizeInBytes);
    EXPECT_EQ(cudaMalloc(&buffer_, s.outputSizeInBytes), cudaSuccess);
    ok(optixAccelBuild(context, nullptr, &o, &in, 1, reinterpret_cast<CUdeviceptr>(temp.get()),
                       s.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(buffer_),
                       s.outputSizeInBytes, &handle, nullptr, 0),
       "optixAccelBuild");
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

} // namespace csktest

// LeakSanitizer's hook (sanitizer/lsan_interface.h). Suppresses leaks inside NVIDIA's OptiX
// library and its compiler, which are reported at exit even with every handle destroyed (driver
// 615.78).
extern "C" char const* __lsan_default_suppressions() {
    return "leak:libnvoptix.so\nleak:libnvidia-gpucomp.so\n";
}
