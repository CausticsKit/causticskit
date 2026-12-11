// What every C ABI object shares: a reference count, its device, and buffers whose bytes
// the device accounts for (PLAN.md 7).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

inline void retain(CSKDeviceImpl* d) noexcept {
    d->refs.fetch_add(1, std::memory_order_relaxed);
}
inline void release(CSKDeviceImpl* d) noexcept {
    if (d->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete d;
}

// An object of the C ABI; it keeps its device alive. Virtual: a concept's CPU and GPU classes
// are deleted through its handle type.
struct Object {
    explicit Object(CSKDeviceImpl* d) : device(d) { retain(d); }
    virtual ~Object() { release(device); }
    Object(Object const&) = delete;
    Object& operator=(Object const&) = delete;

    std::atomic<int> refs{1};
    CSKDeviceImpl* const device;
};

// A call the handle's device cannot do.
[[noreturn]] inline void wrong_device(char const* call) {
    throw Failure(CSK_ERROR_INVALID_OPERATION, std::string(call) + ": not on this kind of device");
}

template <class T> void release_object(T* o) noexcept {
    if (o && o->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete o;
}

// A map's or guide's next generation, from one counter for all of them: none shares one with
// another, so a cache keyed on a generation (a GPU upload's) never takes a new map for the
// one it replaced.
inline uint32_t next_generation() noexcept {
    static std::atomic<uint32_t> last{0};
    return last.fetch_add(1, std::memory_order_relaxed) + 1;
}

// std::allocator whose construct() without arguments writes nothing: allocating storage
// creates objects of an implicit-lifetime type [P0593R6; C++20 intro.object], and an
// allocator may customise construct [C++20 allocator.requirements]. Only for buffers
// that are not appended to: libstdc++ copies by memmove only under std::allocator
// (stl_uninitialized.h, "For nondefault allocators we do not use any of the POD
// optimizations"), and GCC -O2 does not vectorise the per-element copy.
template <class T> struct NoFill : std::allocator<T> {
    template <class U> struct rebind {
        using other = NoFill<U>;
    };
    NoFill() = default;
    template <class U> NoFill(NoFill<U> const&) noexcept {}
    template <class U> void construct(U*) noexcept {}
    template <class U, class A, class... B> void construct(U* p, A&& a, B&&... b) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a), std::forward<B>(b)...);
    }
};

// An array whose capacity the device accounts for, if it has one: bytes are reserved before
// they are allocated, so a refusal throws a Failure and leaves the buffer as it was.
template <class T, class Alloc = std::allocator<T>> class Buffer {
  public:
    Buffer() = default;
    explicit Buffer(CSKDeviceImpl* d) : d_(d) {}
    Buffer(Buffer&& o) noexcept
        : d_(o.d_), v_(std::move(o.v_)), charged_(std::exchange(o.charged_, 0)) {
        o.v_.clear();
    }
    Buffer& operator=(Buffer&& o) noexcept {
        if (this != &o) {
            reset();
            d_ = o.d_;
            v_ = std::move(o.v_);
            o.v_.clear();
            charged_ = std::exchange(o.charged_, 0);
        }
        return *this;
    }
    ~Buffer() { reset(); }

    void resize(std::size_t n, char const* what) {
        charge(n, what);
        v_.resize(n, T{});
    }
    // resize without writing the new elements: their values are indeterminate, so the
    // caller writes every one before any read (the build writes all nodes, records and
    // times). Elements below the old size keep theirs. Charges first, as resize.
    void resize_for_overwrite(std::size_t n, char const* what) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                      "elements that exist once their storage does");
        static_assert(std::is_same_v<Alloc, NoFill<T>>, "std::allocator would write them");
        charge(n, what);
        v_.resize(n);
    }
    // Appends n elements, growing the capacity by doubling where the budget allows and
    // to the exact size where it does not.
    void append(T const* p, std::size_t n, char const* what) {
        static_assert(!std::is_same_v<Alloc, NoFill<T>>, "NoFill copies element by element");
        std::size_t const size = v_.size() + n;
        if (size > v_.capacity()) {
            std::size_t const doubled = std::max(size, 2 * v_.capacity());
            try {
                charge(doubled, what);
                v_.reserve(doubled);
            } catch (Failure const&) {
                charge(size, what);
                v_.reserve(size);
            }
        } else {
            charge(size, what); // a no-op within what reserve or a doubling charged
        }
        v_.insert(v_.end(), p, p + n);
    }
    // Charges and allocates room for n elements, which append then fills without growing.
    void reserve(std::size_t n, char const* what) {
        charge(n, what);
        v_.reserve(n);
    }
    // Frees everything and returns the bytes.
    void reset() noexcept {
        decltype(v_)().swap(v_);
        if (d_ && charged_)
            d_->release(charged_);
        charged_ = 0;
    }

    T* data() { return v_.data(); }
    T const* data() const { return v_.data(); }
    std::size_t size() const { return v_.size(); }
    bool empty() const { return v_.empty(); }
    T& operator[](std::size_t i) { return v_[i]; }
    T const& operator[](std::size_t i) const { return v_[i]; }
    T* begin() { return v_.data(); }
    T* end() { return v_.data() + v_.size(); }

  private:
    void charge(std::size_t n, char const* what) {
        if (n > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()) / sizeof(T))
            throw Failure(CSK_ERROR_OUT_OF_MEMORY, std::string(what) + ": too large");
        int64_t const need = static_cast<int64_t>(n * sizeof(T));
        if (need > charged_) {
            if (d_)
                d_->reserve(need - charged_, what);
            charged_ = need;
        }
    }

    CSKDeviceImpl* d_ = nullptr;
    std::vector<T, Alloc> v_;
    int64_t charged_ = 0;
};

// A Buffer whose resize_for_overwrite writes nothing.
template <class T> using OverwriteBuffer = Buffer<T, NoFill<T>>;

} // namespace detail
CSK_NAMESPACE_END
