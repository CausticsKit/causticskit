// OpenCaustics runtime: header-only C++ RAII over the C ABI.
#pragma once

#include <opencaustics/opencaustics.h>

#include <string>
#include <utility>

OC_NAMESPACE_BEGIN

// A reference-counted handle; Retain and Release are the C ABI's.
template <class H, void (*Retain)(H), void (*Release)(H)> class Handle {
  public:
    Handle() = default;
    explicit Handle(H h) : h_(h) {}
    Handle(Handle const& o) : h_(o.h_) {
        if (h_)
            Retain(h_);
    }
    Handle(Handle&& o) noexcept : h_(std::exchange(o.h_, nullptr)) {}
    Handle& operator=(Handle o) noexcept {
        std::swap(h_, o.h_);
        return *this;
    }
    ~Handle() {
        if (h_)
            Release(h_);
    }
    H get() const { return h_; }
    explicit operator bool() const { return h_ != nullptr; }

  private:
    H h_ = nullptr;
};

struct DeviceDesc : OCDeviceDesc {
    DeviceDesc() { ocDeviceDescInit(this); }
    static DeviceDesc defaults() { return {}; }
};

class Device : public Handle<OCDevice, ocRetainDevice, ocReleaseDevice> {
  public:
    Device() = default;
    explicit Device(DeviceDesc const& d) : Handle(ocNewDevice(&d)) {}

    // The first error since the last call; clears it.
    OCError error(std::string* message = nullptr) const {
        char const* m = nullptr;
        OCError const e = ocGetDeviceError(get(), &m);
        if (message)
            *message = m ? m : "";
        return e;
    }
    bool supports(char const* feature) const { return ocDeviceSupports(get(), feature); }
    double stat(char const* name) const {
        double v = 0.0;
        return ocDeviceGetStat(get(), name, &v) ? v : 0.0;
    }
};

OC_NAMESPACE_END
