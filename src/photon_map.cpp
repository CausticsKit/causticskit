// mr-sanders photon_map.cpp (230e2ac) over the split layout (Q17): the same arithmetic
// in the same order but for knn_radii's search, so the nodes, radii, widths and reach are
// its bits. Its recursion by tbb::parallel_invoke runs here level by level through
// parallel_for; disjoint ranges are independent, so every schedule gives the same tree.
#include "photon_map.h"

#include <causticskit/radius.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <utility>

#include "fp_env.h"

CSK_API_NAMESPACE_BEGIN

namespace {

using csk::PhotonNode;
using csk::detail::Buffer;
using csk::detail::kLeaf;
using csk::detail::OverwriteBuffer;

// MRS kSerialRange (unsourced, mr-sanders): the copies and fills of up to this many
// deposits run on the calling thread, so a Global, PerQuery or Deposited build below it
// and kTreeTask wakes no worker: "The grainsize sets a minimum threshold for
// parallelization" [oneTBB Developer Guide, Controlling Chunking].
constexpr uint32_t kSerialRange = 1u << 14;
// Deposits per task (unsourced). Copies and fills in tasks halved from 100,000 instead
// [ibid.] built 10^5 and 10^6 deposits as fast on twelve threads from 6,250 down; above it,
// 10^5 up to 13% slower. Open question: neither constant is the guide's grainsize, one G
// that is both the threshold and the tasks' size, whose tasks take "at least 100,000 clock
// cycles".
constexpr uint32_t kChunk = 1024;
// The tree's task grain: the split levels leave subtrees of fewer deposits, and about half
// as many at least, each built, given its payload and, but for Knn, reached in one task.
// Tasks take "at least 100,000 clock cycles" [ibid.]. Timed with new deposits every build,
// as SPPM's are (repeated input lets the branch predictor learn a small build), on one
// thread at 3.8 GHz (bench build/sppm threads:1), a 2^10 grain's tasks of 511-512 deposits
// take 127-138k, so every grain from 2^10 does. On the phases the grain runs, 2^10 against
// 2^11 is a tie on the bench's SPPM builds (0.992 [0.977, 1.007]: faster at 16K, about 1% slower
// at 32K and 262K); the tie goes to the least grain (2^12 to 2^14: slower).
constexpr uint32_t kTreeTask = 1u << 10;

// fn(lo, hi) over n deposits in tasks of kChunk, or, up to `grain` (at least kChunk)
// deposits, in one task on the calling thread, which wakes no worker.
template <class F> void for_chunks(CSKDeviceImpl* d, uint32_t n, uint32_t grain, F const& fn) {
    if (n <= grain) {
        fn(0u, n);
        return;
    }
    d->parallel_for(n / kChunk + (n % kChunk != 0), [&](uint32_t c) {
        uint32_t const lo = c * kChunk;
        fn(lo, lo + std::min(kChunk, n - lo));
    });
}

// The j-th range at depth `level` of the implicit tree over n nodes.
std::pair<uint32_t, uint32_t> level_range(uint32_t n, uint32_t level, uint32_t j) {
    uint32_t lo = 0, hi = n;
    for (uint32_t b = level; b-- > 0;) {
        uint32_t const mid = lo + (hi - lo) / 2;
        if (j >> b & 1u)
            lo = mid + 1;
        else
            hi = mid;
    }
    return {lo, hi};
}

// fn(lo, hi) for each range at depth `level` of the implicit tree over n nodes, one task
// each, the root's on the calling thread. A depth's ranges differ in size by at most 1, so
// every range above the serial depth is internal.
template <class F> void for_level(CSKDeviceImpl* d, uint32_t n, uint32_t level, F const& fn) {
    if (level == 0) {
        fn(0u, n);
        return;
    }
    d->parallel_for(1u << level, [&](uint32_t j) {
        auto const [lo, hi] = level_range(n, level, j);
        fn(lo, hi);
    });
}

// fn(lo, hi) for each range above depth `levels`, deepest first, on the calling thread.
template <class F> void for_top(uint32_t n, uint32_t levels, F const& fn) {
    for (uint32_t l = levels; l-- > 0;)
        for (uint32_t j = 0; j < 1u << l; ++j) {
            auto const [lo, hi] = level_range(n, l, j);
            fn(lo, hi);
        }
}

csk::detail::Bounds3f range_bounds(PhotonNode const* e, uint32_t lo, uint32_t hi) {
    csk::detail::Bounds3f b;
    for (uint32_t i = lo; i < hi; ++i)
        b = csk::detail::expand(b, e[i].pos);
    return b;
}

// MRS build_range's step [Jen01c 2.2.2]: a range's median along its widest axis is its
// node; false for a leaf. `box`, if given, is the range's bounds.
bool split(PhotonNode* e, uint32_t lo, uint32_t hi, csk::detail::Bounds3f const* box = nullptr) {
    if (hi - lo <= kLeaf)
        return false;
    int const axis = (box ? *box : range_bounds(e, lo, hi)).max_extent();
    uint32_t const mid = lo + (hi - lo) / 2;
    std::nth_element(e + lo, e + mid, e + hi, [axis](PhotonNode const& a, PhotonNode const& c) {
        return a.pos[axis] < c.pos[axis];
    });
    e[mid].csk_axis = static_cast<uint16_t>(axis);
    return true;
}

// Ranges of at least this many deposits split by all threads at once (unsourced). Of 2^15,
// 2^16 and 2^17, 2^17 built the bench's SPPM builds fastest on twelve threads, through TBB
// and a pool; below it, a range's passes over memory cost more than its nth_element.
constexpr uint32_t kWide = 1u << 17;
// Only the tree's top levels do, the only ones measured (maps of up to 2^18); deeper levels
// split their ranges in parallel, a range a task, and a fixed count keeps bits thread-free.
constexpr uint32_t kWideLevels = 2;

// range_bounds over the device's tasks: min and max do not round, and the chunks' boxes
// join in order, so the box is the serial one.
csk::detail::Bounds3f range_bounds(CSKDeviceImpl* d, PhotonNode const* e, uint32_t lo,
                                   uint32_t hi) {
    uint32_t const n = hi - lo;
    Buffer<csk::detail::Bounds3f> part(d);
    part.resize(n / kChunk + 1, "photon map: bounds"); // the last may be left empty
    for_chunks(d, n, kSerialRange,
               [&](uint32_t a, uint32_t b) { part[a / kChunk] = range_bounds(e, lo + a, lo + b); });
    csk::detail::Bounds3f box;
    for (csk::detail::Bounds3f const& b : part)
        box = {(csk::min)(box.lo, b.lo), (csk::max)(box.hi, b.hi)};
    return box;
}

// Deposits [lo, hi)'s headers into e[lo, hi).
void copy_headers(CSKPassImpl::Taken const& s, PhotonNode* e, uint32_t lo, uint32_t hi) {
    s.each(lo, hi, [&](CSKPassImpl::Taken::Run const& x, uint32_t from, uint32_t to) {
        std::memcpy(&e[from], x.headers + std::size_t{from - x.first} * sizeof(PhotonNode),
                    (to - from) * sizeof(PhotonNode));
    });
}

// split for a wide range, by all threads: they cooperate on the top levels until there
// are subtrees enough [Wald et al. 2014, Embree, sec. 5.2.2]. A Floyd & Rivest [1975,
// Algorithm 489] sample's keys p <= q bracket the median; per-chunk counts, a prefix sum
// [Blelloch 1990] and a scatter through s's headers, node i to deposit i's, part the range
// into the keys below p, equal to p, between, equal to q and above q. A median among the
// equal keys is found; else rounds narrow to its part, which excludes p's and q's, until
// nth_element can finish it. The chunks do not depend on the threads, nor does the order.
void split_wide(CSKDeviceImpl* d, PhotonNode* e, CSKPassImpl::Taken const& s, uint32_t lo,
                uint32_t hi, csk::detail::Bounds3f const* box = nullptr) {
    int const axis = (box ? *box : range_bounds(d, e, lo, hi)).max_extent();
    uint32_t const mid = lo + (hi - lo) / 2;
    uint32_t a = lo, b = hi;
    bool found = false;
    while (!found && b - a > kSerialRange) {
        uint32_t const n = b - a, chunks = n / kChunk + (n % kChunk != 0);
        // Algorithm 489's sample size and deviation; its sample ranks t +- sd bound the key.
        double const z = std::log(static_cast<double>(n));
        auto const m = static_cast<uint32_t>(0.5 * std::exp(2.0 * z / 3.0));
        double const sd = 0.5 * std::sqrt(z * m * (n - m) / n);
        Buffer<float> keys(d);
        keys.resize(m, "photon map: selection sample");
        for (uint32_t i = 0; i < m; ++i)
            keys[i] = e[a + static_cast<uint64_t>(i) * n / m].pos[axis];
        std::sort(keys.begin(), keys.end());
        double const t = static_cast<double>(mid - a) * m / n;
        float const p = keys[static_cast<uint32_t>(std::max(t - sd, 0.0))];
        float const q = keys[static_cast<uint32_t>(std::min(t + sd, m - 1.0))];
        auto const part = [&](PhotonNode const& x) {
            float const k = x.pos[axis];
            return k < p ? 0 : k == p ? 1 : k < q ? 2 : k == q ? 3 : 4;
        };
        constexpr uint32_t kParts = 5;
        Buffer<uint32_t> at(d); // per chunk, its first slot in each part
        at.resize(kParts * std::size_t{chunks}, "photon map: selection counts");
        d->parallel_for(chunks, [&](uint32_t c) {
            uint32_t count[kParts] = {};
            for (uint32_t i = a + c * kChunk, end = std::min(b, i + kChunk); i < end; ++i)
                ++count[part(e[i])];
            std::copy(count, count + kParts, &at[kParts * c]);
        });
        uint32_t first = a, start[kParts + 1];
        for (uint32_t k = 0; k < kParts; ++k) {
            start[k] = first;
            for (uint32_t c = 0; c < chunks; ++c) {
                uint32_t const count = at[kParts * c + k];
                at[kParts * c + k] = first;
                first += count;
            }
        }
        start[kParts] = b;
        d->parallel_for(chunks, [&](uint32_t c) {
            struct Slot {
                uint32_t run;
                uint8_t *next, *end;
            } slot[kParts]; // a copy: the tasks' slots share cache lines
            for (uint32_t k = 0; k < kParts; ++k) {
                uint32_t const i = at[kParts * c + k], r = s.run_of(i);
                CSKPassImpl::Taken::Run const x = s.run(r);
                slot[k] = {r, x.headers + std::size_t{i - x.first} * sizeof(PhotonNode),
                           x.headers + std::size_t{x.n} * sizeof(PhotonNode)};
            }
            for (uint32_t i = a + c * kChunk, end = std::min(b, i + kChunk); i < end; ++i) {
                Slot& to = slot[part(e[i])];
                if (to.next == to.end) {
                    CSKPassImpl::Taken::Run const x = s.run(++to.run);
                    to = {to.run, x.headers, x.headers + std::size_t{x.n} * sizeof(PhotonNode)};
                }
                std::memcpy(to.next, &e[i], sizeof(PhotonNode));
                to.next += sizeof(PhotonNode);
            }
        });
        for_chunks(d, n, kChunk,
                   [&](uint32_t i, uint32_t end) { copy_headers(s, e, a + i, a + end); });
        uint32_t k = 0;
        while (mid >= start[k + 1])
            ++k;
        a = start[k];
        b = start[k + 1];
        found = k == 1 || k == 3; // every key there is the median's
    }
    if (!found)
        std::nth_element(e + a, e + mid, e + b, [axis](PhotonNode const& x, PhotonNode const& y) {
            return x.pos[axis] < y.pos[axis];
        });
    e[mid].csk_axis = static_cast<uint16_t>(axis);
}

void build_range(PhotonNode* e, uint32_t lo, uint32_t hi,
                 csk::detail::Bounds3f const* box = nullptr) {
    if (!split(e, lo, hi, box))
        return;
    uint32_t const mid = lo + (hi - lo) / 2;
    build_range(e, lo, mid);
    build_range(e, mid + 1, hi);
}

// MRS reach_range: the widest radius in [lo, hi), stored on its node (the scalar form of
// Jarosz et al. 2008 Algorithm 1).
float reach_range(PhotonNode* p, uint32_t lo, uint32_t hi) {
    if (lo >= hi)
        return 0.0f;
    uint32_t const mid = lo + (hi - lo) / 2;
    if (hi - lo <= kLeaf) {
        float r = 0.0f;
        for (uint32_t i = lo; i < hi; ++i)
            r = std::max(r, p[i].radius);
        return p[mid].csk_reach = r;
    }
    float const a = reach_range(p, lo, mid);
    float const c = reach_range(p, mid + 1, hi);
    return p[mid].csk_reach = std::max({p[mid].radius, a, c});
}

// What reach_range returned for [lo, hi).
float reach_of(PhotonNode const* p, uint32_t lo, uint32_t hi) {
    return lo < hi ? p[lo + (hi - lo) / 2].csk_reach : 0.0f;
}

uint32_t source(PhotonNode const& p) {
    uint32_t s;
    std::memcpy(&s, &p.csk_reach, sizeof(s));
    return s;
}
void set_source(PhotonNode& p, uint32_t s) {
    std::memcpy(&p.csk_reach, &s, sizeof(s));
}

// A max-heap's top replaced by a smaller x in one sift down, where a pop and a push sift
// twice (Python's heapq.heapreplace; FAISS 1.8.0 heap_replace_top).
void replace_top(float* heap, uint64_t n, float x) {
    uint64_t i = 0;
    for (uint64_t c; (c = 2 * i + 1) < n; i = c) {
        c += (c + 1 < n && heap[c + 1] > heap[c]);
        if (!(heap[c] > x))
            break;
        heap[i] = heap[c];
    }
    heap[i] = x;
}

// knn_radii's Scan (walk; 32: unsourced). With replace_top, mr-sanders' radius stage took
// 0.74-0.82 of its time at kLeaf's scan with a pop and a push, on four scenes, one of them
// also rendered on the GPU (PLAN.md 23).
constexpr uint32_t kKnnScan = 32;

// MRS build: the distance to the Np-th neighbour, capped [Jar08 5, BMP77], by Jensen's
// heap search [Jen01c 2.3.4]; the knn + 1 nearest count the deposit itself. The radius is
// the (knn + 1)-th smallest d2, whatever order the walk finds them in.
void knn_radii(CSKDeviceImpl* d, PhotonNode* p, uint32_t n, uint32_t knn, float cap2) {
    uint64_t const N = uint64_t{knn} + 1;
    for_chunks(d, n, kChunk, [&](uint32_t lo, uint32_t hi) {
        Buffer<float> heap(d);
        heap.resize(std::min<uint64_t>(N, n), "photon map: neighbour heap"); // n at most found
        float* const d2 = heap.data();
        for (uint32_t i = lo; i < hi; ++i) {
            uint64_t k = 0;
            float r2 = cap2;
            csk::detail::walk<kKnnScan>(
                p, n, p[i].pos, [&](uint32_t) { return r2; },
                [&](uint32_t, float x) {
                    if (!(x < r2))
                        return;
                    if (k == N) {
                        replace_top(d2, N, x);
                    } else {
                        d2[k++] = x;
                        std::push_heap(d2, d2 + k);
                    }
                    if (k == N)
                        r2 = d2[0];
                });
            p[i].radius = std::sqrt(r2);
        }
    });
}

// MRS build: a timed deposit's Np + 1 nearest in time among its M + 1 nearest timed ones
// (itself included) set both its radius and its half width [CJ02 7.1, where M = 2 Np], a
// neighbour counted with its mirror images at the shutter's ends [Sil86 2.10]. M also
// grows as the cube root of the timed count (unsourced, mr-sanders, PLAN.md 2); with too
// few neighbours a deposit keeps its radius and gets the whole shutter.
void time_widths(CSKDeviceImpl* d, PhotonNode* p, csk::PhotonTime* times, uint32_t n, uint32_t knn,
                 float cap2) {
    Buffer<uint8_t> timed(d);
    timed.resize(n, "photon map: timed flags");
    uint32_t n_timed = 0;
    for (uint32_t i = 0; i < n; ++i)
        n_timed += timed[i] = times[i].h < 1.0f;
    uint64_t const M =
        std::max(2 * uint64_t{knn}, static_cast<uint64_t>(std::cbrt(static_cast<double>(n_timed))));
    uint64_t const N = M + 1, kept = uint64_t{knn} + 1;
    struct Neighbour {
        float d2, t;
    };
    struct Near {
        float d2, dt;
    };
    auto const farther = [](Neighbour a, Neighbour b) { return a.d2 < b.d2; };
    uint64_t const room = std::min<uint64_t>(N, n_timed); // n_timed at most found
    for_chunks(d, n, kChunk, [&](uint32_t lo, uint32_t hi) {
        Buffer<Neighbour> nb(d);
        Buffer<Near> near(d);
        nb.resize(room, "photon map: time neighbours");
        near.resize(3 * room, "photon map: time neighbours");
        for (uint32_t i = lo; i < hi; ++i) {
            if (!timed[i])
                continue;
            uint64_t k = 0;
            float r2 = cap2;
            float const t = times[i].t;
            csk::detail::walk(
                p, n, p[i].pos, [&](uint32_t) { return r2; },
                [&](uint32_t j, float x) {
                    if (!(x < r2) || !timed[j])
                        return;
                    if (k == N)
                        std::pop_heap(nb.begin(), nb.begin() + k--, farther);
                    nb[k++] = {x, times[j].t};
                    std::push_heap(nb.begin(), nb.begin() + k, farther);
                    if (k == N)
                        r2 = nb[0].d2;
                });
            if (k < kept) {
                times[i].h = 1.0f;
                continue;
            }
            for (uint64_t j = 0; j < k; ++j) {
                Neighbour const e = nb[j];
                near[3 * j] = {e.d2, std::abs(e.t - t)};
                near[3 * j + 1] = {e.d2, e.t + t};
                near[3 * j + 2] = {e.d2, 2.0f - e.t - t};
            }
            std::nth_element(near.begin(), near.begin() + kept - 1, near.begin() + 3 * k,
                             [](Near a, Near b) { return a.dt < b.dt; });
            r2 = 0.0f;
            float h = 0.0f;
            for (uint64_t j = 0; j < kept; ++j) {
                r2 = std::max(r2, near[j].d2);
                h = std::max(h, near[j].dt);
            }
            times[i].h = std::min(h, 1.0f);
            p[i].radius = std::sqrt(r2);
        }
    });
}

// PLAN.md 3.3: v1 defines time widths for Knn only, so the pass is not taken.
void refuse_timed(CSKPassImpl const& pass, CSKRadiusDesc const& radius) {
    if (pass.desc.timed && radius.policy != CSK_RADIUS_KNN)
        throw csk::detail::Failure(CSK_ERROR_UNSUPPORTED,
                                   "cskPhotonMapBuild: timed deposits take the Knn policy only");
}

// In a handler: its exception's code and message if it is a lack of room, which a build
// over fewer deposits may not run into; else CSK_ERROR_NONE.
CSKError out_of_room(char const*& message) {
    try {
        throw;
    } catch (csk::detail::Failure const& f) {
        message = f.what();
        return f.code == CSK_ERROR_CAPACITY || f.code == CSK_ERROR_OUT_OF_MEMORY ? f.code
                                                                                 : CSK_ERROR_NONE;
    } catch (std::bad_alloc const&) {
        message = "out of memory";
        return CSK_ERROR_OUT_OF_MEMORY;
    } catch (...) {
        return CSK_ERROR_NONE;
    }
}

// A build's phases, timed in this order; they sum to "photon_map.build_seconds".
constexpr char const* kPhases[] = {"photon_map.take_seconds",    "photon_map.copy_seconds",
                                   "photon_map.top_seconds",     "photon_map.bottom_seconds",
                                   "photon_map.payload_seconds", "photon_map.radius_seconds",
                                   "photon_map.reach_seconds"};

} // namespace

void CSKPhotonMapImpl::build(CSKPassImpl& pass, CSKRadiusDesc const& radius) {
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
        csk::detail::FtzScope const ftz; // the serial steps' mode, as every task's
        CSKPassImpl::Taken taken = pass.take();
        taken.index();
        lap();
        uint32_t const n = taken.n;
        nodes_.resize_for_overwrite(n, "photon map: nodes");
        PhotonNode* const p = nodes_.data();
        CSKRadiusPolicy const policy = radius.policy;
        // PerQuery: kernel_radius then clips every photon's to the query's.
        float const constant = policy == CSK_RADIUS_GLOBAL
                                   ? csk::radius::global(radius.r0, radius.alpha, radius.pass,
                                                         static_cast<int>(radius.dims))
                                   : std::numeric_limits<float>::infinity();
        // A node holds its deposit's index in csk_reach until the payload follows it.
        for_chunks(device, n, kSerialRange, [&](uint32_t lo, uint32_t hi) {
            copy_headers(taken, p, lo, hi);
            for (uint32_t i = lo; i < hi; ++i) {
                set_source(p[i], i);
                p[i].csk_axis = 0;
                if (policy == CSK_RADIUS_GLOBAL || policy == CSK_RADIUS_PER_QUERY)
                    p[i].radius = constant;
                // 0 is never found and inf takes the query's; NaN would hide its whole range
                // from the walk, and a negative radius squares to a positive one.
                else if (policy == CSK_RADIUS_DEPOSITED && !(p[i].radius >= 0.0f))
                    throw csk::detail::Failure(CSK_ERROR_INVALID_ARGUMENT,
                                               "cskPhotonMapBuild: a Deposited radius is NaN or "
                                               "negative");
            }
        });
        record_bytes_ = pass.desc.record_bytes;
        lap();

        // The root's box: its split's, and the walk's start.
        csk::detail::Bounds3f const box =
            n >= kWide ? range_bounds(device, p, 0, n) : range_bounds(p, 0, n);
        lo_ = n ? box.lo : csk::Vec3f(csk::detail::kInfinity);
        hi_ = n ? box.hi : csk::Vec3f(-csk::detail::kInfinity);
        uint32_t levels = 0;
        while (n >> levels >= kTreeTask)
            ++levels;
        // Knn keeps MRS's splits, and so its bits. The pass's headers, copied, are the scratch.
        bool const knn = policy == CSK_RADIUS_KNN;
        for (uint32_t l = 0; l < levels; ++l) {
            csk::detail::Bounds3f const* const b = l ? nullptr : &box;
            if (!knn && l < kWideLevels && n >> l >= kWide)
                for (uint32_t r = 0; r < 1u << l; ++r) {
                    auto const [lo, hi] = level_range(n, l, r);
                    split_wide(device, p, taken, lo, hi, b);
                }
            else
                for_level(device, n, l, [&](uint32_t lo, uint32_t hi) { split(p, lo, hi, b); });
        }
        lap();

        // Records (rb bytes each) and times into their nodes' order, out of place so the
        // loads are independent; csk_reach, which MRS leaves 0 off a range's middle, zeroed.
        std::size_t const rb = record_bytes_;
        OverwriteBuffer<uint8_t> records(device);
        OverwriteBuffer<csk::PhotonTime> times(device);
        records.resize_for_overwrite(n * rb, "photon map: records");
        times.resize_for_overwrite(pass.desc.timed ? n : 0, "photon map: times");
        auto const payload = [&](uint32_t i) {
            uint32_t const s = source(p[i]);
            CSKPassImpl::Taken::Run const x = taken.run(taken.run_of(s));
            if (rb)
                std::memcpy(records.data() + i * rb, x.records + (s - x.first) * rb, rb);
            if (!times.empty())
                std::memcpy(&times[i], x.times + std::size_t{s - x.first} * sizeof(times[i]),
                            sizeof(times[i]));
            p[i].csk_reach = 0.0f;
        };
        // One task a subtree: its tree, its payload and, unless its radii need the whole
        // tree (Knn), its reach.
        for_level(device, n, levels, [&](uint32_t lo, uint32_t hi) {
            build_range(p, lo, hi, levels ? nullptr : &box);
            for (uint32_t i = lo; i < hi; ++i)
                payload(i);
            if (!knn)
                reach_range(p, lo, hi);
        });
        lap();
        for_top(n, levels, [&](uint32_t lo, uint32_t hi) { payload(lo + (hi - lo) / 2); });
        records_ = std::move(records);
        times_ = std::move(times);
        taken.reset();
        lap();

        if (knn) {
            float const cap2 = radius.max_radius * radius.max_radius;
            knn_radii(device, p, n, radius.knn, cap2);
            if (!times_.empty())
                time_widths(device, p, times_.data(), n, radius.knn, cap2);
        }
        lap();

        if (knn)
            for_level(device, n, levels, [p](uint32_t lo, uint32_t hi) { reach_range(p, lo, hi); });
        for_top(n, levels, [p](uint32_t lo, uint32_t hi) {
            uint32_t const mid = lo + (hi - lo) / 2;
            p[mid].csk_reach =
                std::max({p[mid].radius, reach_of(p, lo, mid), reach_of(p, mid + 1, hi)});
        });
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

void CSKPhotonMapImpl::run(CSKPassImpl& pass, CSKRadiusDesc const& radius, uint64_t count,
                           CSKPhotonRangeFunction trace, CSKPhotonRangeFunction use, void* user) {
    refuse_timed(pass, radius);
    // A Knn radius depends on the other deposits stored, so a range's map would give a
    // different estimate: such a run fails as a whole (PLAN.md 7).
    bool const split = radius.policy != CSK_RADIUS_KNN;
    struct Reset {
        std::atomic<bool>& retrying;
        ~Reset() { retrying.store(false, std::memory_order_relaxed); }
    } const reset{pass.retrying};
    for (uint64_t first = 0; first < count;) {
        uint64_t const last = first + std::min(split ? pass.run_photons : count, count - first);
        bool const retry = split && last - first > 1;
        clear(); // the last range's map, which use() is done with
        pass.retrying.store(retry, std::memory_order_relaxed);
        trace(user, first, last);
        pass.retrying.store(false, std::memory_order_relaxed);
        try {
            build(pass, radius);
        } catch (...) {
            char const* message = nullptr;
            CSKError const code = retry ? out_of_room(message) : CSK_ERROR_NONE;
            if (code == CSK_ERROR_NONE)
                throw;
            device->warn(code, message);
            pass.run_photons = (last - first) / 2;
            continue;
        }
        try {
            use(user, first, last);
        } catch (...) {
            clear(); // a failed run leaves the map empty
            throw;
        }
        first = last;
    }
}

CSKPhotonMapData CSKPhotonMapImpl::data() const {
    return {reinterpret_cast<CSKPhotonHeader const*>(nodes_.data()),
            records_.data(),
            reinterpret_cast<CSKPhotonTime const*>(times_.empty() ? nullptr : times_.data()),
            static_cast<uint32_t>(nodes_.size()),
            record_bytes_,
            generation_};
}

void CSKPhotonMapImpl::gather(CSKQuery const& q, CSKKernel k, CSKGatherFunction visit,
                              void* user) const {
    csk::PhotonMapView<uint8_t> const m{nodes_.data(),
                                        records_.data(),
                                        times_.empty() ? nullptr : times_.data(),
                                        static_cast<uint32_t>(nodes_.size()),
                                        lo_,
                                        hi_};
    csk::Query query;
    query.x = {q.x[0], q.x[1], q.x[2]};
    query.u = q.u;
    query.r = q.r;
    query.time = q.time;
    csk::gather(m, query, k == CSK_KERNEL_CONE ? csk::Kernel::Cone : csk::Kernel::Uniform,
                [&](uint32_t i, float w) { visit(user, i, w); });
}

void CSKPhotonMapImpl::clear() noexcept {
    generation_ = csk::detail::next_generation();
    discard();
}

void CSKPhotonMapImpl::bounds(float lo[3], float hi[3]) const {
    for (int a = 0; a < 3; ++a) {
        lo[a] = lo_[a];
        hi[a] = hi_[a];
    }
}

void CSKPhotonMapImpl::discard() noexcept {
    lo_ = csk::Vec3f(csk::detail::kInfinity);
    hi_ = csk::Vec3f(-csk::detail::kInfinity);
    nodes_.reset();
    records_.reset();
    times_.reset();
    record_bytes_ = 0;
}

CSK_API_NAMESPACE_END
