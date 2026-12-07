// The OptiX test harness (critic G4): a context on each CUDA device a test uses, a pipeline over
// OptiX-IR modules (csk_optix_ir), a GAS over boxes and device arrays. Pipelines compile at OptiX's
// default optimization level, or at level 0 where the environment sets CSK_OPTIX_LEVEL_0=1;
// contexts run in validation mode where it sets CSK_OPTIX_VALIDATION=1 (critic G13), as
// tests/gpu/CMakeLists.txt runs every test. Arrays, pipelines and GASes are made and used with
// their context's CUDA device current. Failures are gtest's.
#pragma once

#include <cuda_runtime_api.h>
#include <optix.h>

#include <atomic>
#include <cstddef>
#include <map>
#include <vector>

#include <gtest/gtest.h>

namespace csktest {

// Device memory for n Ts, zeroed.
template <class T> class DeviceArray {
  public:
    explicit DeviceArray(std::size_t n) : n_(n) {
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&p_), bytes() ? bytes() : 1), cudaSuccess);
        EXPECT_EQ(cudaMemset(p_, 0, bytes()), cudaSuccess);
    }
    explicit DeviceArray(std::vector<T> const& v) : DeviceArray(v.size()) {
        EXPECT_EQ(cudaMemcpy(p_, v.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    }
    DeviceArray(DeviceArray const&) = delete;
    DeviceArray& operator=(DeviceArray const&) = delete;
    ~DeviceArray() { EXPECT_EQ(cudaFree(p_), cudaSuccess); }

    T* get() const { return p_; }
    std::size_t bytes() const { return n_ * sizeof(T); }
    std::vector<T> download() const {
        std::vector<T> v(n_);
        EXPECT_EQ(cudaMemcpy(v.data(), p_, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        return v;
    }

  private:
    T* p_ = nullptr;
    std::size_t n_;
};

// A test with an OptiX context on CUDA device 0; skipped where the process sees no CUDA device.
// Each prints and records the driver, the level and the validation mode (critic G12). OptiX's
// log is printed, and an error in it fails the test. TearDown destroys the contexts, so a test's
// pipelines and GASes are built in its body, not held by a fixture.
class OptixTest : public ::testing::Test {
  public:
    // CUDA device `device` made current, and its context, created at the first call.
    OptixDeviceContext on(int device);

  protected:
    void SetUp() override;
    void TearDown() override;
    OptixDeviceContext context = nullptr; // on(0)
    std::atomic<int> log_errors{0}; // the log callback's thread safety is ours (optix_types.h)

  private:
    std::map<int, OptixDeviceContext> contexts_;
    bool validation_ = false;
};

// An entry function in modules[module]; no module, no program.
struct Entry {
    int module = -1;
    char const* name = nullptr;
};
struct HitGroup {
    Entry is, ah, ch;
};
struct Programs {
    std::vector<char const*> modules; // OptiX-IR files: CSK_IR_<name>
    Entry raygen;
    std::vector<Entry> miss{Entry{}};      // no program, as OptiX allows (optix_types.h)
    std::vector<HitGroup> hit{HitGroup{}}; // SBT offset i is hit[i]
    unsigned payload = 8;
    unsigned trace_depth = 1;
};

OptixCompileOptimizationLevel optimization_level(); // as the environment asks

// Launch params are declared extern "C" __constant__ params in each module; primitives are
// custom; any traversable graph.
class Pipeline {
  public:
    Pipeline(OptixDeviceContext context, Programs const& p,
             OptixCompileOptimizationLevel level = optimization_level());
    Pipeline(Pipeline const&) = delete;
    Pipeline& operator=(Pipeline const&) = delete;
    ~Pipeline();
    explicit operator bool() const { return pipeline_ != nullptr; }

    // Launches width x height and waits for it.
    template <class P> void launch(P const& params, unsigned width, unsigned height = 1) const {
        launch(&params, sizeof(P), width, height);
    }
    void launch(void const* params, std::size_t bytes, unsigned width, unsigned height) const;

  private:
    std::vector<OptixModule> modules_;
    std::vector<OptixProgramGroup> groups_;
    OptixPipeline pipeline_ = nullptr;
    void* records_ = nullptr;
    OptixShaderBindingTable sbt_{};
};

// A GAS of one custom primitive a box, under one SBT record, its any-hit called once a
// primitive (optix_programs.h).
class Gas {
  public:
    Gas(OptixDeviceContext context, std::vector<OptixAabb> const& boxes);
    Gas(Gas const&) = delete;
    Gas& operator=(Gas const&) = delete;
    ~Gas() { EXPECT_EQ(cudaFree(buffer_), cudaSuccess); }
    OptixTraversableHandle handle = 0;

  private:
    void* buffer_ = nullptr;
};

} // namespace csktest
