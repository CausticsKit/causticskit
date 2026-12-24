// The OptiX test harness: contexts, pipelines, a GAS over boxes and device arrays. Set
// CSK_OPTIX_LEVEL_0=1 for optimisation level 0 and CSK_OPTIX_VALIDATION=1 for validation mode.
// Objects are made and used with the CUDA device of their context current. Failures go to gtest.
#pragma once

#include <atomic>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <map>
#include <optix.h>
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

// A test with an OptiX context on CUDA device 0, skipped if the process sees no CUDA device. An
// error in OptiX's log fails the test. TearDown destroys the contexts, so a test builds its
// pipelines and GASes in its body, not in a fixture.
class OptixTest : public ::testing::Test {
  public:
    // Makes CUDA device `device` current and returns its context, created at the first call.
    OptixDeviceContext on(int device);

  protected:
    void SetUp() override;
    void TearDown() override;
    OptixDeviceContext context = nullptr; // on(0)
    std::atomic<int> log_errors{0}; // atomic: the log callback must be thread-safe (optix_types.h)

  private:
    std::map<int, OptixDeviceContext> contexts_;
    bool validation_ = false;
};

// An entry function in modules[module]. A negative module means no program.
struct Entry {
    int module = -1;
    char const* name = nullptr;
};
struct HitGroup {
    Entry is, ah, ch;
};
struct Programs {
    std::vector<char const*> modules; // OptiX-IR or PTX files: CSK_IR_<name>, CSK_PTX_<name>
    Entry raygen;
    std::vector<Entry> miss{Entry{}};      // no program, as OptiX allows (optix_types.h)
    std::vector<HitGroup> hit{HitGroup{}}; // SBT offset i is hit[i]
    unsigned payload = 8;
    unsigned trace_depth = 1;
};

OptixCompileOptimizationLevel optimization_level(); // level 0 or the default, by the environment

// A pipeline. Each module declares the launch params as extern "C" __constant__ params.
// Primitives are custom and any traversable graph is allowed.
class Pipeline {
  public:
    Pipeline(OptixDeviceContext context, Programs const& p,
             OptixCompileOptimizationLevel level = optimization_level());
    Pipeline(Pipeline const&) = delete;
    Pipeline& operator=(Pipeline const&) = delete;
    ~Pipeline();
    explicit operator bool() const { return pipeline_ != nullptr; }

    // Launches width x height and waits for the launch to finish.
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

// A GAS with one custom primitive per box and one SBT record. The any-hit program is called
// once per primitive (optix_programs.h).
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
