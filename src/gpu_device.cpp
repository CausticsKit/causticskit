// The GPU device: its context, errors, budget and memory. libcuda is reached through the CUDA
// runtime's entry points, so the library links only cudart; OptiX through the host's function
// table, so it names no table of its own.
#include "gpu_device.h"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "gpu_accel.h"
#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// The driver calls the device makes, at the versions CUDA 12.0 resolves them to.
struct Driver {
    PFN_cuCtxGetCurrent_v4000 get_current;
    PFN_cuCtxSetCurrent_v4000 set_current;
    PFN_cuDeviceGet_v2000 device_get;
    PFN_cuDevicePrimaryCtxRetain_v7000 primary_retain;
    PFN_cuDevicePrimaryCtxRelease_v11000 primary_release;
    PFN_cuGetErrorName_v6000 error_name;
};

template <class F> void entry_point(F& f, char const* name) {
    void* p = nullptr;
#if CUDART_VERSION >= 12050 // which deprecates the other (CUDA 13's cuda_runtime_api.h)
    check_cuda(cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault),
               "cudaGetDriverEntryPointByVersion");
#else
    check_cuda(cudaGetDriverEntryPoint(name, &p, cudaEnableDefault), "cudaGetDriverEntryPoint");
#endif
    if (!p)
        throw Failure(CSK_ERROR_DEVICE, std::string("the CUDA driver has no ") + name);
    f = reinterpret_cast<F>(p);
}

// Found once; a failed search is tried again at the next call.
Driver const& driver() {
    static Driver const d = [] {
        Driver r{};
        entry_point(r.get_current, "cuCtxGetCurrent");
        entry_point(r.set_current, "cuCtxSetCurrent");
        entry_point(r.device_get, "cuDeviceGet");
        entry_point(r.primary_retain, "cuDevicePrimaryCtxRetain");
        entry_point(r.primary_release, "cuDevicePrimaryCtxRelease");
        entry_point(r.error_name, "cuGetErrorName");
        return r;
    }();
    return d;
}

void check_cu(CUresult r, char const* call) {
    if (r == CUDA_SUCCESS)
        return;
    char const* name = nullptr;
    if (driver().error_name(r, &name) != CUDA_SUCCESS || !name)
        name = "an unknown CUresult";
    throw Failure(r == CUDA_ERROR_OUT_OF_MEMORY ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_DEVICE,
                  std::string(call) + ": " + name);
}

// Open PGL fork flat/Fit.cu enter(): the call does nothing, and the error stays for its owner.
void enter() {
    cudaError_t const e = cudaPeekAtLastError();
    if (e != cudaSuccess)
        throw Failure(CSK_ERROR_DEVICE, std::string("a CUDA error not the library's is pending: ") +
                                            cudaGetErrorName(e));
}

} // namespace

void check_optix(OptixFunctionTable const& t, OptixResult r, char const* call) {
    if (r != OPTIX_SUCCESS)
        throw Failure(CSK_ERROR_DEVICE, std::string(call) + ": " + t.optixGetErrorName(r));
}

void check_cuda(int error, char const* call) {
    auto const e = static_cast<cudaError_t>(error);
    if (e == cudaSuccess)
        return;
    (void)cudaGetLastError();
    throw Failure(e == cudaErrorMemoryAllocation ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_DEVICE,
                  std::string(call) + ": " + cudaGetErrorName(e));
}

Gpu::~Gpu() {
    if (primary >= 0)
        (void)driver().primary_release(primary); // found when it was retained
    if (parent)
        release(parent);
}

Scope::Scope(Gpu const& g, bool enter_) {
    if (enter_)
        enter();
    CUcontext caller = nullptr;
    check_cu(driver().get_current(&caller), "cuCtxGetCurrent");
    if (caller != g.context) {
        check_cu(driver().set_current(static_cast<CUcontext>(g.context)), "cuCtxSetCurrent");
        caller_ = caller;
        switched_ = true;
    }
}

Scope::~Scope() {
    if (switched_)
        (void)driver().set_current(static_cast<CUcontext>(caller_));
}

int64_t automatic_gpu_budget(Gpu const& g) {
    Scope const s(g);
    std::size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::size_t const reserve = std::size_t{256} << 20; // unsourced (causticskit.h)
    if (free_b <= reserve)
        throw Failure(CSK_ERROR_OUT_OF_MEMORY,
                      "the automatic budget: " + std::to_string(free_b >> 20) +
                          " MiB free on the CUDA device, at most the 256 "
                          "MiB it leaves");
    return static_cast<int64_t>(free_b - reserve);
}

CSKDeviceImpl* new_gpu_device(CSKDeviceImpl* parent, CSKGpuDeviceDesc const& gd, CSKDeviceDesc d) {
    if (gd.optix_context && !gd.optix_function_table)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                      "CSKGpuDeviceDesc: an OptiX context without its function table "
                      "(csk::GpuDeviceDesc sets it where OptiX 9's <optix_function_table.h> "
                      "comes before causticskit.hpp)");
    // The table's layout is the one this file was compiled with.
    if (gd.optix_context && gd.optix_abi_version != OPTIX_ABI_VERSION)
        throw Failure(CSK_ERROR_VERSION_MISMATCH,
                      "CSKGpuDeviceDesc: the host's OPTIX_ABI_VERSION " +
                          std::to_string(gd.optix_abi_version) + " is not the library's " +
                          std::to_string(OPTIX_ABI_VERSION));
    // Before enter(): in a process without a CUDA device cudaPeekAtLastError reports
    // cudaErrorNoDevice too, which is no error of the host's.
    int n = 0;
    check_cuda(cuda_device_count(n), "cudaGetDeviceCount");
    enter();
    if (gd.cuda_device < 0 || gd.cuda_device >= n)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                      "CSKGpuDeviceDesc: cuda_device is no CUDA device of this process");
    auto g = std::make_shared<Gpu>();
    g->desc = gd;
    if (parent) {
        retain(parent);
        g->parent = parent;
    }
    g->context = gd.cuda_context;
    if (!g->context) {
        CUdevice dev{};
        check_cu(driver().device_get(&dev, gd.cuda_device), "cuDeviceGet");
        CUcontext c = nullptr;
        check_cu(driver().primary_retain(&c, dev), "cuDevicePrimaryCtxRetain");
        g->context = c;
        g->primary = dev;
    }
    {
        Scope const s(*g, false);
        int current = -1;
        check_cuda(cudaGetDevice(&current), "cudaGetDevice");
        if (current != gd.cuda_device)
            throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                          "CSKGpuDeviceDesc: cuda_context is no context of cuda_device");
        if (gd.optix_context) {
            auto const& t = *static_cast<OptixFunctionTable const*>(gd.optix_function_table);
            auto const c = static_cast<OptixDeviceContext>(gd.optix_context);
            auto const limit = [&](OptixDeviceProperty p, uint32_t& v) {
                check_optix(t, t.optixDeviceContextGetProperty(c, p, &v, sizeof(v)),
                            "optixDeviceContextGetProperty");
            };
            limit(OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS, g->max_primitives_per_gas);
            limit(OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET, g->max_sbt_offset);
            limit(OPTIX_DEVICE_PROPERTY_LIMIT_NUM_BITS_INSTANCE_VISIBILITY_MASK,
                  g->visibility_mask_bits);
        }
        if (gd.memory_budget == CSK_MEMORY_BUDGET_AUTO)
            d.memory_budget = automatic_gpu_budget(*g);
        else
            d.memory_budget = gd.memory_budget;
    }
    auto* const impl = new CSKDeviceImpl(d);
    impl->gpu = std::move(g);
    return impl;
}

void DeviceMemory::allocate(CSKDeviceImpl* d, std::size_t bytes, std::size_t alignment,
                            char const* what) {
    reset();
    if (bytes == 0)
        return;
    if (bytes > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
        throw Failure(CSK_ERROR_OUT_OF_MEMORY, std::string(what) + ": too large");
    Gpu const& g = *d->gpu;
    Scope const s(g, false);
    d->reserve(static_cast<int64_t>(bytes), what);
    void* p = nullptr;
    if (g.desc.alloc) {
        p = g.desc.alloc(g.desc.alloc_user, g.desc.stream, bytes, alignment);
        if (!p) {
            d->release(static_cast<int64_t>(bytes));
            throw Failure(CSK_ERROR_OUT_OF_MEMORY, std::string(what) + ": " +
                                                       std::to_string(bytes) +
                                                       " bytes refused by the host's allocator");
        }
    } else if (cudaError_t const e = cudaMalloc(&p, bytes); e != cudaSuccess) {
        d->release(static_cast<int64_t>(bytes));
        check_cuda(e, "cudaMalloc");
    }
    d_ = d;
    p_ = p;
    bytes_ = bytes;
    alignment_ = alignment;
}

void DeviceMemory::upload(CSKDeviceImpl* d, void const* from, std::size_t bytes, char const* what) {
    allocate(d, bytes, 16, what);
    if (bytes)
        check_cuda(cudaMemcpyAsync(p_, from, bytes, cudaMemcpyDefault,
                                   static_cast<cudaStream_t>(d->gpu->desc.stream)),
                   "cudaMemcpyAsync");
}

void read_back(CSKDeviceImpl* d, void* to, void const* from, std::size_t bytes) {
    auto const stream = static_cast<cudaStream_t>(d->gpu->desc.stream);
    check_cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

void drain(CSKDeviceImpl* d) noexcept {
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(d->gpu->desc.stream));
    (void)cudaGetLastError();
}

void DeviceMemory::reset() noexcept {
    if (!p_)
        return;
    Gpu const& g = *d_->gpu;
    try {
        Scope const s(g, false);
        if (g.desc.free) {
            g.desc.free(g.desc.alloc_user, g.desc.stream, p_, bytes_, alignment_);
        } else {
            // A release runs whatever is pending: an error is consumed only if it is the free's
            // (Open PGL fork flat/Fit.cu fitDestroy).
            bool const clean = cudaPeekAtLastError() == cudaSuccess;
            if (cudaFree(p_) != cudaSuccess && clean)
                (void)cudaGetLastError();
        }
    } catch (...) { // the driver could not switch contexts (shutting down at exit?): p_ is left
    }
    d_->release(static_cast<int64_t>(bytes_));
    p_ = nullptr;
    bytes_ = 0;
}

} // namespace detail
CSK_NAMESPACE_END
