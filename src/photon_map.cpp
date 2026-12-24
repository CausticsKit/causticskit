// The CPU photon map: the deposits sorted by Morton code, and their tree (tree.h). The sort is
// stable and the tree follows from the order, so every thread schedule gives the same map.
#include "photon_map.h"

#include <causticskit/radius.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <utility>

#include "fp_env.h"
#include "knn.h"
#include "run_passes.h"
#include "tree.h"

CSK_NAMESPACE_BEGIN
namespace detail {

namespace {

// Loops over at most this many deposits run on the calling thread (oneTBB's grainsize).
constexpr uint32_t kSerialRange = 1u << 12;
constexpr uint32_t kChunk = 1u << 10;      // deposits per task
constexpr uint32_t kSearchChunk = 1u << 7; // per neighbour-search task, whose times vary most
constexpr uint32_t kSortChunk = 1u << 14;  // per sort task, which counts kDigits digits

// Calls fn(lo, hi) over n deposits in tasks of `chunk`, or in order on the calling thread.
template <class F>
void for_chunks(CSKDeviceImpl* d, uint32_t n, F const& fn, uint32_t chunk = kChunk) {
    uint32_t const chunks = n / chunk + (n % chunk != 0);
    auto const run = [&](uint32_t c) { fn(c * chunk, c * chunk + std::min(chunk, n - c * chunk)); };
    if (n > kSerialRange)
        return d->parallel_for(chunks, run);
    for (uint32_t c = 0; c < chunks; ++c)
        run(c);
}

PhotonHeader const* headers(Pass::Taken::Run const& x) {
    return reinterpret_cast<PhotonHeader const*>(x.headers);
}

struct Codes {
    uint64_t* code;
    uint32_t* deposit;
};

// Sorts keys by code with a stable radix sort [Blelloch 1990 sec. 1.3]: per digit, the counts of
// each chunk, their prefix sums and a scatter to the other array. The result is in `keys`.
void sort(CSKDeviceImpl* d, Codes keys, Codes other, uint32_t n) {
    constexpr uint32_t kDigitBits = 8, kDigits = 1u << kDigitBits;
    Buffer<uint32_t> at(d); // for each chunk, the next place of each digit
    at.resize(std::size_t{n / kSortChunk + 1} * kDigits, "photon map: digits");
    for (uint32_t shift = 0; shift < 64; shift += kDigitBits) { // an even number of digits
        auto const digit = [&](uint32_t i) { return keys.code[i] >> shift & (kDigits - 1); };
        std::fill(at.begin(), at.end(), 0u);
        for_chunks(
            d, n,
            [&](uint32_t lo, uint32_t hi) {
                uint32_t* const count = &at[std::size_t{lo / kSortChunk} * kDigits];
                for (uint32_t i = lo; i < hi; ++i)
                    ++count[digit(i)];
            },
            kSortChunk);
        uint32_t next = 0;
        for (uint32_t k = 0; k < kDigits; ++k)
            for (std::size_t c = k; c < at.size(); c += kDigits)
                next += std::exchange(at[c], next);
        for_chunks(
            d, n,
            [&](uint32_t lo, uint32_t hi) {
                uint32_t* const to = &at[std::size_t{lo / kSortChunk} * kDigits];
                for (uint32_t i = lo; i < hi; ++i) {
                    uint32_t const j = to[digit(i)]++;
                    other.code[j] = keys.code[i];
                    other.deposit[j] = keys.deposit[i];
                }
            },
            kSortChunk);
        std::swap(keys, other);
    }
}

// Writes the first photon of each leaf of the tree to `first` and returns the number of leaves.
uint32_t leaves(CSKDeviceImpl* d, Parts const& items, OverwriteBuffer<uint32_t>& first) {
    uint32_t const n = items.n;
    first.resize_for_overwrite(n, "photon map: leaves");
    Buffer<uint32_t> found(d);
    found.resize(n / kChunk + 1, "photon map: leaves");
    for_chunks(d, n, [&](uint32_t lo, uint32_t hi) { // written from the start of the chunk
        uint32_t k = lo;
        for (uint32_t i = lo; i < hi; ++i)
            if (items.starts_leaf(i, kLeaf))
                first[k++] = i;
        found[lo / kChunk] = k - lo;
    });
    uint32_t m = 0;
    for (uint32_t c = 0; c < found.size(); m += found[c++])
        std::copy_n(first.data() + std::size_t{c} * kChunk, found[c], first.data() + m);
    return m;
}

// An atomic that a Buffer can hold.
struct Climbed : std::atomic<uint32_t> {
    Climbed() : atomic(0) {}
    Climbed(Climbed const&) : Climbed() {}
    // Never run, but std::vector::resize does not compile without it in libstdc++ before 14.4
    // and 15.3.
    Climbed& operator=(Climbed const&) {
        store(0);
        return *this;
    }
};

// Makes the nodes and the root of the tree over the balls (Tree::climb).
void climb(CSKDeviceImpl* d, Tree const& tree, PhotonBall const* balls) {
    Buffer<Climbed> climbed(d);
    climbed.resize(tree.m, "photon map: tree");
    for_chunks(d, tree.m, [&](uint32_t lo, uint32_t hi) {
        for (uint32_t l = lo; l < hi; ++l)
            tree.climb(
                l, [&](uint32_t i) { return box_of(balls[i]); },
                [&](uint32_t j, uint32_t x) {
                    return climbed[j].exchange(x, std::memory_order_acq_rel);
                });
    });
}

// A cap on the squared distance from x to its N-th neighbour: the path through the photon `last`,
// whose N-th neighbour is at last.radius [Zho08 App. A, Algorithm 7, there through a node's
// centre]. 2^-20 covers the rounding, and 2^-61 the squares that the CPU flushes to zero
// (fp_env.h).
float cap_through(PhotonBall const& last, Vec3f x, float cap2) {
    float const r = (last.radius + length(x - last.pos)) * (1.0f + 0x1p-20f) + 0x1p-61f;
    return std::min(cap2, r * r);
}

// Sets the Knn radius (knn_radius2) of each photon whose radius is still infinite.
void knn_radii(CSKDeviceImpl* d, PhotonMapView<uint8_t> const& m, PhotonBall* balls, uint32_t knn,
               float cap2) {
    uint64_t const N = uint64_t{knn} + 1;
    for_chunks(
        d, m.n,
        [&](uint32_t lo, uint32_t hi) {
            Buffer<float> heap(d);
            heap.resize(std::min<uint64_t>(N, m.n),
                        "photon map: neighbour heap"); // at most n are found
            for (uint32_t i = lo; i < hi; ++i)
                if (!(balls[i].radius < kInfinity))
                    balls[i].radius = std::sqrt(
                        knn_radius2(m, i, N, cap2, MaxHeap<float, uint64_t>{heap.data(), N}));
        },
        kSearchChunk);
}

#if CSK_ENABLE_GPU
// knn_radii on a GPU device. Returns false if the device cannot run the stage or the stage fails,
// which d reports as a warning. The CPU stage then finds the same radii.
bool knn_radii(CSKDeviceImpl* d, CSKDeviceImpl* gpu, PhotonMapView<uint8_t> const& m,
               uint32_t m_nodes, PhotonBall* balls, uint32_t knn, float cap2) {
    if (m.n == 0 || knn >= kKnnMost)
        return false;
    try {
        gpu_knn_radii(gpu, m, m_nodes, knn, cap2, balls);
        return true;
    } catch (Failure const& f) {
        d->warn(f.code, f.what());
    }
    return false;
}
#endif

// Sets the radii and time widths of the timed photons (time_width in knn.h). The radius of every
// other photon, and of a timed photon without enough neighbours, stays infinite.
void time_widths(CSKDeviceImpl* d, Tree const& tree, PhotonMapView<uint8_t> const& m,
                 PhotonBall* balls, PhotonTime* times, uint32_t knn, float cap2) {
    uint32_t n_timed = 0;
    for (uint32_t i = 0; i < m.n; ++i) {
        balls[i].radius = time_as_radius(times[i]);
        n_timed += timed(balls[i]);
    }
    climb(d, tree, balls);
    Buffer<float> radii(d);
    radii.resize(m.n, "photon map: time widths");
    uint64_t const N = time_neighbours(knn, n_timed), kept = uint64_t{knn} + 1;
    uint64_t const room = std::min<uint64_t>(N, n_timed); // at most n_timed are found
    for_chunks(
        d, m.n,
        [&](uint32_t lo, uint32_t hi) {
            Buffer<TimeNeighbour> nb(d);
            Buffer<TimeImage> images(d);
            nb.resize(room, "photon map: time neighbours");
            images.resize(std::min(kept, room), "photon map: time neighbours");
            PhotonBall last{{}, kInfinity};
            for (uint32_t i = lo; i < hi; ++i) {
                radii[i] = kInfinity;
                if (!timed(balls[i]))
                    continue;
                float rN = cap_through(last, balls[i].pos, cap2), r2;
                if (time_width(m, i, N, kept, rN, nb.data(),
                               MaxHeap<TimeImage, uint64_t>{images.data(), kept}, r2, times[i].h))
                    radii[i] = std::sqrt(r2);
                last = {balls[i].pos, std::sqrt(rN)};
            }
        },
        kSearchChunk);
    for (uint32_t i = 0; i < m.n; ++i)
        balls[i].radius = radii[i];
    climb(d, tree, balls);
}

// Time widths are defined for the Knn policy only. Throws before the pass is taken.
void refuse_timed(Pass const& pass, CSKRadiusDesc const& radius) {
    if (pass.desc.timed && radius.policy != CSK_RADIUS_KNN)
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      "cskPhotonMapBuild: timed deposits take the Knn policy only");
}

// A build's phases, timed in this order; they sum to "photon_map.build_seconds".
constexpr char const* kPhases[] = {"photon_map.take_seconds",    "photon_map.sort_seconds",
                                   "photon_map.payload_seconds", "photon_map.tree_seconds",
                                   "photon_map.radius_seconds",  "photon_map.refit_seconds"};

} // namespace

void check_radius(CSKRadiusDesc const* r) {
    auto const check = [](bool ok, char const* message) {
        if (!ok)
            throw Failure(CSK_ERROR_INVALID_ARGUMENT, message);
    };
    check(r && r->size >= sizeof(CSKRadiusDesc),
          "CSKRadiusDesc: not initialized by cskRadiusDescInit");
    check(r->policy >= CSK_RADIUS_KNN && r->policy <= CSK_RADIUS_DEPOSITED,
          "CSKRadiusDesc: unknown policy");
    check(r->knn >= 1 && r->max_radius > 0.0f, "CSKRadiusDesc: knn < 1 or max_radius <= 0");
    if (r->policy == CSK_RADIUS_GLOBAL)
        check(r->r0 > 0.0f && r->r0 < 3.40282347e38f && r->alpha > 0.0f && r->alpha <= 1.0f &&
                  (r->dims == 2 || r->dims == 3),
              "CSKRadiusDesc: Global needs 0 < r0 < inf, 0 < alpha <= 1, dims 2 or 3");
}

void check_build(Object const& map, Store const* store, CSKRadiusDesc const* radius,
                 char const* what) {
    check_store(map, store, what);
    check_radius(radius);
}

CpuPhotonMap::CpuPhotonMap(CSKDeviceImpl* d, CSKDeviceImpl* knn)
    : CSKPhotonMapImpl(d), knn_(knn), balls_(d), nodes_(d), bits_(d), records_(d), times_(d) {
    if (knn_)
        retain(knn_);
}

CpuPhotonMap::~CpuPhotonMap() {
    if (knn_)
        release(knn_);
}

void CpuPhotonMap::build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) {
    empty();
    check_build(*this, store, radius, "cskPhotonMapBuild");
    build(static_cast<CpuStore<CSKPhotonDepositsImpl>&>(*store).p, *radius);
}

void CpuPhotonMap::build(Pass& pass, CSKRadiusDesc const& radius) {
    [[maybe_unused]] CSKDeviceImpl* const gpu = knn_;
    policy_ = radius.policy;
    try {
        refuse_timed(pass, radius);
        using Clock = std::chrono::steady_clock;
        Clock::time_point const start = Clock::now();
        Clock::time_point t = start;
        double phase[std::size(kPhases)];
        std::size_t k = 0;
        auto const lap = [&] {
            Clock::time_point const now = Clock::now();
            phase[k++] = std::chrono::duration<double>(now - t).count();
            t = now;
        };
        FtzScope const ftz; // the serial steps run in the FP mode of the tasks
        // A derived capacity leaves room only for the map of its own pass. Larger arrays (from
        // another store or a download) are freed, and so is the last map if the pass is copied.
        if (!pass.desc.timed)
            times_.reset();
        nodes_.reset(); // the node count depends on the photons' positions, not on their count
        auto const over = [&](int64_t bytes, int64_t each) {
            return bytes > 0 && (each == 0 || (bytes - 1) / each >= pass.capacity);
        };
        if (over(balls_.charged(), sizeof(PhotonBall)) ||
            over(records_.charged(), pass.desc.record_bytes) ||
            over(times_.charged(), sizeof(PhotonTime)))
            discard();
        Pass::Taken taken = pass.take();
        uint32_t const n = taken.n;
        if (n > kMaxItems)
            throw Failure(CSK_ERROR_CAPACITY, "cskPhotonMapBuild: more than 2^27 deposits");
        if (!taken.in_place())
            discard();
        taken.index();
        lap();

        CSKRadiusPolicy const policy = radius.policy;
        Buffer<Bounds3f> part(device); // the bounds of each chunk; min and max do not round
        part.resize(n / kChunk + 1, "photon map: bounds");
        for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
            Bounds3f b;
            taken.each(lo, hi, [&](Pass::Taken::Run const& x, uint32_t from, uint32_t to) {
                for (uint32_t i = from; i < to; ++i) {
                    PhotonHeader const& h = headers(x)[i - x.first];
                    b = expand(b, h.pos);
                    // A radius of 0 is never found and inf takes the query's radius, but a
                    // negative radius would square to a positive one.
                    if (policy == CSK_RADIUS_DEPOSITED && !(h.radius >= 0.0f))
                        throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                                      "cskPhotonMapBuild: a Deposited radius is NaN or negative");
                }
            });
            part[lo / kChunk] = b;
        });
        auto const whole = [&] {
            Bounds3f box;
            for (Bounds3f const& b : part)
                box = {(csk::min)(box.lo, b.lo), (csk::max)(box.hi, b.hi)};
            return box;
        };
        balls_.resize_for_overwrite(n, "photon map: photons");
        OverwriteBuffer<uint64_t> code(device);
        OverwriteBuffer<uint32_t> deposit(device);
        code.resize_for_overwrite(n, "photon map: codes");
        deposit.resize_for_overwrite(n, "photon map: order");
        Codes const keys{code.data(), deposit.data()};
        Morton const of_all(whole());
        for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
            taken.each(lo, hi, [&](Pass::Taken::Run const& x, uint32_t from, uint32_t to) {
                for (uint32_t i = from; i < to; ++i) {
                    keys.code[i] = of_all(headers(x)[i - x.first].pos);
                    keys.deposit[i] = i;
                }
            });
        });
        // The sort uses the photon array (16 B each) as its other array. A later step fills it.
        static_assert(sizeof(PhotonBall) >= sizeof(*keys.code) + sizeof(*keys.deposit));
        auto* const spare = reinterpret_cast<uint64_t*>(balls_.data());
        Codes const other{spare, reinterpret_cast<uint32_t*>(spare + n)};
        sort(device, keys, other, n);
        // The header of the i-th photon in code order.
        auto const header = [&](uint32_t i) -> PhotonHeader const& {
            uint32_t const s = keys.deposit[i];
            Pass::Taken::Run const x = taken.run(taken.run_of(s));
            return headers(x)[s - x.first];
        };
        std::atomic<uint32_t> crowd = 0;
        for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
            Bounds3f b;
            uint32_t found = 0;
            for (uint32_t i = lo; i < hi; ++i)
                if (crowded(keys.code, n, i)) {
                    b = expand(b, header(i).pos);
                    ++found;
                }
            part[lo / kChunk] = b;
            crowd += found;
        });
        bool const twice = slows(crowd, n);
        Morton const of_crowd(whole());
        if (twice)
            for (bool const second : {true, false}) { // a stable sort: the second key goes first
                for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
                    for (uint32_t i = lo; i < hi; ++i) {
                        Vec3f const x = header(i).pos;
                        keys.code[i] = second ? of_all.within(x, of_crowd) : of_all(x);
                    }
                });
                sort(device, keys, other, n);
            }
        lap();

        // One radius for every photon. +inf stands for the query's radius (kernel_radius) or a
        // Knn radius not found yet.
        float const one = policy == CSK_RADIUS_GLOBAL
                              ? csk::radius::global(radius.r0, radius.alpha, radius.pass,
                                                    static_cast<int>(radius.dims))
                              : std::numeric_limits<float>::infinity();
        std::size_t const rb = record_bytes_ = pass.desc.record_bytes;
        bits_.resize_for_overwrite(n, "photon map: host bits");
        records_.resize_for_overwrite(n * rb, "photon map: records");
        times_.resize_for_overwrite(pass.desc.timed ? n : 0, "photon map: times");
        PhotonBall* const balls = balls_.data();
        uint8_t* const records = records_.data();
        PhotonTime* const times = times_.empty() ? nullptr : times_.data();
        for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
            for (uint32_t i = lo; i < hi; ++i) {
                uint32_t const s = keys.deposit[i];
                Pass::Taken::Run const x = taken.run(taken.run_of(s));
                PhotonHeader const& h = headers(x)[s - x.first];
                balls[i] = {h.pos, policy == CSK_RADIUS_DEPOSITED ? h.radius : one};
                bits_[i] = h.host_bits;
                if (rb)
                    std::memcpy(records + i * rb, x.records + (s - x.first) * rb, rb);
                if (times)
                    std::memcpy(&times[i], x.times + std::size_t{s - x.first} * sizeof(times[i]),
                                sizeof(times[i]));
            }
        });
        taken.reset();
        deposit.reset();
        lap();

        OverwriteBuffer<uint64_t> parts(device);
        parts.resize_for_overwrite(n, "photon map: tree");
        for_chunks(device, n, [&](uint32_t lo, uint32_t hi) {
            for (uint32_t j = lo; j < std::min(hi, n - 1); ++j) {
                uint64_t const second = twice && code[j] == code[j + 1]
                                            ? of_all.within(balls[j].pos, of_crowd) ^
                                                  of_all.within(balls[j + 1].pos, of_crowd)
                                            : 0;
                parts[j] = parting(code[j] ^ code[j + 1], second, j);
            }
        });
        code.reset();
        Parts const items{parts.data(), n};
        OverwriteBuffer<uint32_t> first(device);
        uint32_t const m = leaves(device, items, first);
        nodes_.resize_for_overwrite(m ? m - 1 : 0, "photon map: nodes");
        Tree const tree{items, first.data(), m, nodes_.data(), &root_};
        climb(device, tree, balls);
        lap();

        bool const knn = policy == CSK_RADIUS_KNN;
        if (knn) {
            float const cap2 = radius.max_radius * radius.max_radius;
            PhotonMapView<uint8_t> const view{balls,         nullptr, nullptr, nullptr,
                                              nodes_.data(), root_,   n};
            if (times)
                time_widths(device, tree, view, balls, times, radius.knn, cap2);
            bool on_gpu = false;
#if CSK_ENABLE_GPU
            on_gpu = gpu && knn_radii(device, gpu, view, tree.m - 1, balls, radius.knn, cap2);
#endif
            if (!on_gpu)
                knn_radii(device, view, balls, radius.knn, cap2);
        }
        lap();
        if (knn)
            climb(device, tree, balls);
        lap();

        device->add_stat("photon_map.build_seconds",
                         std::chrono::duration<double>(t - start).count());
        for (k = 0; k < std::size(kPhases); ++k)
            device->add_stat(kPhases[k], phase[k]);
        device->add_stat("photon_map.deposits", n);
    } catch (...) {
        discard();
        throw;
    }
}

void CpuPhotonMap::run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* r, uint64_t count,
                       CSKRangeFunction trace, CSKRangeFunction use, void* user) {
    clear();
    check_build(*this, store, r, "cskPhotonMapRunPasses");
    if (!trace || !use)
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskPhotonMapRunPasses: null function");
    Pass& pass = static_cast<CpuStore<CSKPhotonDepositsImpl>&>(*store).p;
    CSKRadiusDesc const& radius = *r;
    refuse_timed(pass, radius);
    // A Knn radius depends on the other deposits stored, so the map of a part of a range would
    // give a different estimate. A Knn run is therefore not split and fails as a whole.
    run_passes(
        *device, pass.run_photons, pass.retrying, radius.policy != CSK_RADIUS_KNN, count,
        [&] { clear(); },
        [&](uint64_t a, uint64_t b) {
            pass.clear();
            trace(user, a, b);
        },
        [&] { build(pass, radius); }, [&](uint64_t a, uint64_t b) { use(user, a, b); });
}

CSKPhotonMapData CpuPhotonMap::data() const {
    CSKPhotonMapData d{};
    d.balls = reinterpret_cast<CSKPhotonBall const*>(balls_.empty() ? nullptr : balls_.data());
    d.records = records_.empty() ? nullptr : records_.data();
    d.times = reinterpret_cast<CSKPhotonTime const*>(times_.empty() ? nullptr : times_.data());
    d.host_bits = bits_.empty() ? nullptr : bits_.data();
    d.nodes = reinterpret_cast<CSKPhotonNode const*>(nodes_.empty() ? nullptr : nodes_.data());
    std::memcpy(&d.root, &root_, sizeof(d.root));
    d.count = static_cast<uint32_t>(balls_.size());
    d.node_count = static_cast<uint32_t>(nodes_.size());
    d.record_bytes = record_bytes_;
    d.generation = generation_;
    d.policy = policy_;
    return d;
}

void CpuPhotonMap::clear() noexcept {
    generation_ = next_generation();
    discard();
}

CpuPhotonMap::Arrays CpuPhotonMap::receive(CSKPhotonMapData const& d) {
    clear();
    balls_.resize_for_overwrite(d.count, "photon map: photons");
    nodes_.resize_for_overwrite(d.node_count, "photon map: nodes");
    bits_.resize_for_overwrite(d.count, "photon map: host bits");
    records_.resize_for_overwrite(std::size_t{d.count} * d.record_bytes, "photon map: records");
    times_.resize_for_overwrite(d.times ? d.count : 0, "photon map: times");
    return {balls_.data(), nodes_.data(), bits_.data(), records_.data(), times_.data()};
}

void CpuPhotonMap::take(CSKPhotonMapData const& d) noexcept {
    std::memcpy(static_cast<void*>(&root_), &d.root, sizeof(root_));
    record_bytes_ = d.record_bytes;
    policy_ = d.policy;
    generation_ = d.generation;
}

void CpuPhotonMap::empty() noexcept {
    generation_ = next_generation();
    root_ = {};
    balls_.clear();
    nodes_.clear();
    bits_.clear();
    records_.clear();
    times_.clear();
    record_bytes_ = 0;
}

void CpuPhotonMap::discard() noexcept {
    root_ = {};
    balls_.reset();
    nodes_.reset();
    bits_.reset();
    records_.reset();
    times_.reset();
    record_bytes_ = 0;
}

} // namespace detail
CSK_NAMESPACE_END
