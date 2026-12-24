// GPU benchmarks: photon map builds and in-kernel lookups with cuBQL's BVH as the baseline, the
// library's batched calls by tree walk and on RT cores, beams, and a CPU build with device radii.
// This file defines OptiX's function table and instantiates cuBQL's builders.
// clang-format off
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <causticskit/causticskit.hpp>
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include <cuBQL/bvh.h>
#include <cuBQL/queries/common/knn.h>
#include <cuBQL/traversal/fixedBoxQuery.h>
#include <cuBQL/traversal/fixedRadiusQuery.h>
#include <cuBQL/traversal/rayQueries.h>
#include <cuBQL/traversal/shrinkingRadiusQuery.h>
// clang-format on

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "beams.h"
#include "measure.h"
#include "photons.h"

namespace gpu_bench {

using namespace bench;
using bench::check;
using csk::Kernel;
using csk::PhotonBall;
using csk::Query;
using csk::RayQuery;
using csk::Vec3f;

constexpr uint32_t kGroup = 128; // threads per block: four warps, each a tile of the image
constexpr uint32_t kTileWidth = 8, kTileHeight = 4;

uint32_t groups(uint32_t n) {
    return (n + kGroup - 1) / kGroup;
}

void check(cudaError_t e) {
    bench::check(e == cudaSuccess, cudaGetErrorString(e));
}

template <class T> class Array {
  public:
    explicit Array(std::size_t n) : n_(n) { check(cudaMalloc(&p_, bytes())); }
    explicit Array(std::vector<T> const& v) : Array(v.size()) {
        check(cudaMemcpy(p_, v.data(), bytes(), cudaMemcpyHostToDevice));
    }
    Array(Array const&) = delete;
    Array& operator=(Array const&) = delete;
    ~Array() { cudaFree(p_); }

    T* get() const { return p_; }
    std::size_t bytes() const { return n_ * sizeof(T); }

  private:
    T* p_ = nullptr;
    std::size_t n_;
};
template <class T> std::vector<T> download(T const* p, std::size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// CUDA device 0 with an OptiX context, never destroyed because values cached by `last` outlive
// statics. Both sides allocate from CUDA's default pool, which is set to keep freed memory.
csk::Device const& gpu() {
    static csk::Device const& device = *[] {
        check(cudaSetDevice(0)); // creates the primary context, which OptiX uses
        cudaMemPool_t pool;
        uint64_t keep = UINT64_MAX;
        check(cudaDeviceGetDefaultMemPool(&pool, 0));
        check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
        OptixDeviceContextOptions const o{};
        csk::GpuDeviceDesc d;
        OptixDeviceContext context = nullptr;
        check(optixInit() == OPTIX_SUCCESS &&
                  optixDeviceContextCreate(nullptr, &o, &context) == OPTIX_SUCCESS,
              "no OptiX context");
        d.optix_context = context;
        d.memory_budget = 0; // unlimited: AUTO would count the pool's kept memory as used
        d.alloc = [](void*, void* stream, std::size_t bytes, std::size_t) -> void* {
            void* p = nullptr;
            cudaError_t const e = cudaMallocAsync(&p, bytes, static_cast<cudaStream_t>(stream));
            return e == cudaSuccess ? p : nullptr;
        };
        d.free = [](void*, void* stream, void* p, std::size_t, std::size_t) {
            cudaFreeAsync(p, static_cast<cudaStream_t>(stream));
        };
        return new csk::Device(d);
    }();
    return device;
}
void check_gpu(bool ok) {
    std::string message;
    if (!ok)
        gpu().error(&message);
    check(ok, message);
}

// The seconds that f takes on the CPU and the device, starting from an idle device.
template <class F> double seconds(F const& f) {
    check(cudaDeviceSynchronize());
    return bench::seconds([&] {
        f();
        check(cudaDeviceSynchronize());
    });
}

// A photon on both sides: a position and radius (16 bytes), and this record in a separate array.
struct Flux {
    Vec3f flux;
    uint32_t id; // the deposit's index
};
using Map = csk::PhotonMapView<Flux>;

// The library's lookups: gather(q, visit) calls visit(i, weight) for each photon found.
struct LibView {
    Map map;
    template <class V> __device__ void gather(Query const& q, V const& visit) const {
        csk::gather(map, q, Kernel::Uniform, visit);
    }
    template <class V> __device__ void gather(RayQuery const& q, V const& visit) const {
        csk::gather_ray(map, q, Kernel::Uniform, [&](uint32_t i, float, float w) { visit(i, w); });
    }
};

// The photons' radii: one global radius r, each photon's own, or its own clipped to the query's
// radius, as a hybrid renderer clips to a pixel's footprint [CK20 6.1].
enum Radii { kOne, kOwn, kClipped };
char const* const kRadiiName[] = {"global", "knn", "knn_clipped"};

// The cuBQL baseline's lookups, over a BVH of the photons' positions or, for kOwn, of their
// balls. `map` holds the photons in the tree's order, so a leaf's photons are read without its
// index array: tested faster than cuBQL's forEachPrim, which reads the indices.
template <Radii kRadii> struct BvhView {
    cuBQL::bvh3f tree;
    Map map;
    float r;

    template <class F> __device__ auto leaves(F const& f) const {
        return [&f, ids = tree.primIDs](uint32_t const* leaf, uint32_t n) {
            auto const first = static_cast<uint32_t>(leaf - ids);
            for (uint32_t i = first; i < first + n; ++i)
                f(i);
            return CUBQL_CONTINUE_TRAVERSAL;
        };
    }
    template <class V> __device__ void gather(Query const& q, V const& visit) const {
        cuBQL::vec3f const x(q.x.x, q.x.y, q.x.z);
        float const w = csk::kernel(Kernel::Uniform, 1.0f, 0.0f, r); // once per query
        auto const photon = [&](uint32_t i) {
            PhotonBall const p = map.balls[i];
            float const d2 = length_squared(p.pos - q.x);
            float const own = kRadii == kOne   ? r
                              : kRadii == kOwn ? p.radius
                                               : csk::kernel_radius(p.radius, q.r);
            if (d2 < own * own)
                visit(i, kRadii == kOne ? w : csk::kernel(Kernel::Uniform, 1.0f, d2, own));
        };
        if constexpr (kRadii == kOwn) {
            cuBQL::fixedBoxQuery::forEachLeaf(leaves(photon), tree, cuBQL::box3f(x));
        } else {
            float const most = kRadii == kOne ? r : q.r;
            cuBQL::fixedRadiusQuery::forEachLeaf(leaves(photon), tree, x, most * most);
        }
    }
    template <class V> __device__ void gather(RayQuery const& q, V const& visit) const {
        static_assert(kRadii == kOwn);
        auto const photon = [&](uint32_t i) {
            if (float const w = csk::ray_visit(map, i, q, Kernel::Uniform).w; w > 0.0f)
                visit(i, w);
        };
        cuBQL::fixedRayQuery::forEachLeaf(
            leaves(photon), tree,
            cuBQL::ray3f({q.o.x, q.o.y, q.o.z}, {q.d.x, q.d.y, q.d.z}, q.t0, q.t1));
    }
};

// A lookup's result: the flux it finds [Jen01c 2.3.1] or, for the checks, the count of photons
// it finds and a sum of their hashed ids (Knuth's multiplicative hash).
struct Estimate {
    Vec3f sum;
    __device__ void add(Flux const& p, float w) { sum = sum + p.flux * w; }
};
struct Ids {
    uint32_t n = 0, sum = 0;
    __device__ void add(Flux const& p, float) {
        ++n;
        sum += (p.id + 1) * 2654435761u;
    }
};
template <class Out, class View, class Q> __global__ void gather(View view, Q const* q, Out* out) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    Out o{};
    view.gather(q[i], [&](uint32_t j, float w) { o.add(view.map.records[j], w); });
    out[i] = o;
}

// A frame's lookups, one tile per warp. Radii are clipped to `clip` if it is > 0.
template <class Q> struct Frame {
    Array<Q> q;
    explicit Frame(Dist dist, float clip = 0.0f) : q(make(dist, clip)) {}
    static std::vector<Q> make(Dist dist, float clip) {
        std::vector<Q> v;
        if constexpr (std::is_same_v<Q, Query>) {
            v = image_points(dist, kTileWidth, kTileHeight);
            for (Query& i : v)
                i.r = clip;
        } else {
            v = image_rays(kTileWidth, kTileHeight);
            for (RayQuery& i : v)
                i.r0 = clip;
        }
        return v;
    }
    template <class Out, class View> void launch(View const& view, Out* out) const {
        gather<Out><<<groups(kPixels), kGroup>>>(view, q.get(), out);
    }
};

template <class Desc> Desc desc(CSKGpuAccel accel) {
    Desc d;
    d.gpu.accel = accel;
    return d;
}

// The library's map, by tree walk or on RT cores, with or without timed photons [CJ02].
class Lib {
  public:
    explicit Lib(Deposits const& in, CSKGpuAccel accel = CSK_GPU_ACCEL_NONE, bool timed = false)
        : n_(static_cast<uint32_t>(in.d.size())), records_(records(in)), headers_(headers(in)),
          times_(in.t), store_(gpu(), slots(n_, timed)),
          map(gpu(), desc<csk::PhotonMapDesc>(accel)) {}

    static std::vector<Flux> records(Deposits const& in) {
        std::vector<Flux> v;
        for (csk::RgbPhoton const& p : in.rec)
            v.push_back({p.flux, p.guide});
        return v;
    }
    // Stores the deposits in device memory, as a renderer's kernel would.
    void store() {
        store_.clear();
        auto const s = store_.slots();
        check(cudaMemcpy(s.headers, headers_.get(), headers_.bytes(), cudaMemcpyDeviceToDevice));
        check(cudaMemcpy(s.records, records_.get(), records_.bytes(), cudaMemcpyDeviceToDevice));
        if (s.times)
            check(cudaMemcpy(s.times, times_.get(), times_.bytes(), cudaMemcpyDeviceToDevice));
        check(cudaMemset(s.stored, 1, n_));
        check_gpu(store_.compact(n_));
    }
    // Stores the deposits, then returns the seconds of the build. For Knn that includes the radii.
    double build(Radii radii, float r) {
        store();
        return seconds([&] {
            check_gpu(map.build(store_, radii == kOne ? csk::Radius::global(r, 2.0f / 3.0f, 0)
                                                      : csk::Radius::knn(kFound, kSceneRadius)));
        });
    }
    template <Radii> LibView view(float) const { return {map.view<Flux>()}; }

  private:
    static std::vector<csk::PhotonHeader> headers(Deposits const& in) {
        std::vector<csk::PhotonHeader> v(in.d.size());
        for (std::size_t i = 0; i < v.size(); ++i)
            v[i].pos = in.d[i].pos;
        return v;
    }
    static csk::DepositsDesc slots(uint32_t n, bool timed) {
        csk::DepositsDesc d;
        d.slots = n;
        d.timed = timed;
        return d;
    }

    uint32_t n_;
    Array<Flux> records_;
    Array<csk::PhotonHeader> headers_;
    Array<csk::PhotonTime> times_;
    csk::PhotonDeposits<Flux> store_;

  public:
    csk::PhotonMap map;
};

// The balls' bounding boxes, which are the positions where the radii are 0.
__global__ void boxes(PhotonBall const* balls, cuBQL::box3f* out, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonBall const b = balls[i];
    cuBQL::vec3f const x(b.pos.x, b.pos.y, b.pos.z);
    out[i] = cuBQL::box3f(x - b.radius, x + b.radius);
}
// Puts the photons into the tree's order.
__global__ void order(PhotonBall const* from, Flux const* records, uint32_t* prims,
                      PhotonBall* balls, Flux* out, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    balls[i] = from[prims[i]];
    out[i] = records[prims[i]];
    prims[i] = i;
}
// Each photon's radius, defined as the library's (src/knn.h): the distance to its kFound-th
// nearest other photon, at most kSceneRadius.
__global__ void find_radii(BvhView<kOne> view, PhotonBall* balls, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Vec3f const x = balls[i].pos;
    cuBQL::knn::Candidate nearest[kFound + 1];
    cuBQL::knn::Result found{0, kSceneRadius * kSceneRadius};
    auto const leaf = view.leaves([&](uint32_t j) {
        cuBQL::knn::insert_linear(nearest, kFound + 1,
                                  {static_cast<int>(j), length_squared(balls[j].pos - x)}, found);
    });
    cuBQL::shrinkingRadiusQuery::forEachLeaf(
        [&](uint32_t const* ids, uint32_t count) {
            leaf(ids, count);
            return found.sqrDistMax;
        },
        view.tree, {x.x, x.y, x.z}, found.sqrDistMax);
    balls[i].radius = sqrtf(found.sqrDistMax);
}

// The baseline uses cuBQL's fastest builder, by radix-sorted Morton codes, with 64-bit codes
// (tested faster in lookups than its default 32). Its default spatial-median builder is slower
// to build for nearly the same lookups. Leaves of 24 had the fastest lookups among 8 to 48.
constexpr int kBvhLeaf = 24;
class Bvh {
  public:
    explicit Bvh(Deposits const& in)
        : n_(static_cast<uint32_t>(in.d.size())), deposits_(points(in)),
          deposited_(Lib::records(in)), balls_(n_), records_(n_), boxes_(n_) {}
    Bvh(Bvh const&) = delete;
    Bvh& operator=(Bvh const&) = delete;
    ~Bvh() { clear(); }

    // The seconds of a build that does the same work as Lib::build.
    double build(Radii radii) {
        clear();
        return seconds([&] { run(radii); });
    }
    template <Radii kRadii> BvhView<kRadii> view(float r) const {
        Map m;
        m.balls = balls_.get();
        m.records = records_.get();
        m.n = n_;
        return {tree_, m, r};
    }

  private:
    void clear() {
        if (tree_.nodes)
            cuBQL::cuda::free(tree_);
        tree_.nodes = nullptr;
    }
    void run(Radii radii) {
        boxes<<<groups(n_), kGroup>>>(deposits_.get(), boxes_.get(), n_);
        cuBQL::cuda::radixBuilder<uint64_t>(tree_, boxes_.get(), n_, cuBQL::BuildConfig(kBvhLeaf));
        order<<<groups(n_), kGroup>>>(deposits_.get(), deposited_.get(), tree_.primIDs,
                                      balls_.get(), records_.get(), n_);
        if (radii == kOne)
            return;
        find_radii<<<groups(n_), kGroup>>>(view<kOne>(0.0f), balls_.get(), n_);
        if (radii == kClipped)
            return;
        boxes<<<groups(n_), kGroup>>>(balls_.get(), boxes_.get(), n_);
        cuBQL::cuda::refit(tree_, boxes_.get());
    }
    static std::vector<PhotonBall> points(Deposits const& in) {
        std::vector<PhotonBall> v;
        for (csk::Deposit const& d : in.d)
            v.push_back({d.pos, 0.0f});
        return v;
    }

    uint32_t n_;
    Array<PhotonBall> deposits_;
    Array<Flux> deposited_;
    Array<PhotonBall> balls_;
    Array<Flux> records_;
    Array<cuBQL::box3f> boxes_;
    cuBQL::bvh3f tree_{};
};

// Both sides over the same deposits. Throws unless cuBQL's radii equal the library's to rounding.
template <Radii kRadii> struct Sides {
    Dist dist;
    float r; // the radius at which a pixel finds `found` photons
    Lib lib, timed;
    Bvh cubql;

    Sides(Dist d, uint32_t n, uint32_t found)
        : dist(d), r(fixed_radius(d, n, found)), lib(*last<Deposits>(d, n)),
          timed(*last<Deposits>(d, n), CSK_GPU_ACCEL_NONE, true), cubql(*last<Deposits>(d, n)) {
        lib.build(kRadii, r);
        cubql.build(kRadii);
        if (kRadii == kOne)
            return;
        timed.build(kRadii, r); // Knn is the only policy that takes moving photons
        std::vector<float> own[2];
        for (Map const& m :
             {lib.template view<kRadii>(r).map, cubql.template view<kRadii>(r).map}) {
            std::vector<PhotonBall> const b = download(m.balls, n);
            std::vector<Flux> const rec = download(m.records, n);
            std::vector<float>& of = own[!own[0].empty()];
            of.resize(n);
            for (uint32_t i = 0; i < n; ++i)
                of[rec[i].id] = b[i].radius;
        }
        for (uint32_t i = 0; i < n; ++i)
            check(std::abs(own[0][i] - own[1][i]) <= 1e-6f * own[0][i],
                  "a radius differs from the library's at deposit " + std::to_string(i));
    }

    // The frame. kClipped clips at half the radius that finds `found` photons.
    template <class Q> Frame<Q> const& frame() const {
        return *last<Frame<Q>>(dist, kRadii == kClipped ? 0.5f * r : 0.0f);
    }
    // The mean number of photons that a lookup finds. Throws unless cuBQL's lookups find the same
    // photons as the library's, except for one lookup in 10^5: cuBQL's rounded boxes can lose a
    // photon at the edge of its ball.
    template <class Q> double found() const {
        auto const ids = [&](auto const& side) {
            Array<Ids> out(kPixels);
            frame<Q>().launch(side.template view<kRadii>(r), out.get());
            return download(out.get(), kPixels);
        };
        std::vector<Ids> const a = ids(lib), b = ids(cubql);
        uint64_t total = 0, other = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            total += a[i].n;
            other += a[i].n != b[i].n || a[i].sum != b[i].sum;
        }
        check(total > 0, "no lookup finds a photon");
        check(other <= kPixels / 100000,
              "lookups that differ from the library's: " + std::to_string(other));
        return static_cast<double>(total) / kPixels;
    }
};

// Storing a wave of n photons that are all deposits: the copies into the slots, then compact.
void store(benchmark::State& state, uint32_t n) {
    Lib lib(*last<Deposits>(kFloor, n));
    measure(state, [&] { return seconds([&] { lib.store(); }); });
}

// A build from photons in device memory.
template <Radii kRadii> void build(benchmark::State& state, Dist dist, uint32_t n) {
    Sides<kRadii> s(dist, n, kFound);
    s.template found<Query>();
    Lib rt(*last<Deposits>(dist, n), CSK_GPU_ACCEL_IAS);
    auto const time = [&](Lib& side) { return [&] { return side.build(kRadii, s.r); }; };
    std::vector<Rival> rivals{{"cubql", [&] { return s.cubql.build(kRadii); }}, {"rt", time(rt)}};
    measure(state, time(s.lib), rivals);
}

// A build of timed photons beside a build of the same photons untimed. A separate benchmark,
// not a rival in `build`, because what runs beside a build can change the GPU's clock frequency.
void build_timed(benchmark::State& state, Dist dist, uint32_t n) {
    Lib timed(*last<Deposits>(dist, n), CSK_GPU_ACCEL_NONE, true), still(*last<Deposits>(dist, n));
    auto const time = [](Lib& side) { return [&] { return side.build(kOwn, 0.0f); }; };
    measure(state, time(timed), {{"still", time(still)}});
}

// A frame's lookups in the caller's kernel.
template <Radii kRadii, class Q>
void lookups(benchmark::State& state, Dist dist, uint32_t n, uint32_t found) {
    auto const sides = last<Sides<kRadii>>(dist, n, found);
    Sides<kRadii> const& s = *sides;
    state.counters["found"] = s.template found<Q>();
    Array<Estimate> out(kPixels);
    auto const time = [&](auto const& side) {
        return [&, view = side.template view<kRadii>(s.r)] {
            return seconds([&] { s.template frame<Q>().launch(view, out.get()); });
        };
    };
    std::vector<Rival> rivals{{"cubql", time(s.cubql)}};
    if (kRadii != kOne)
        rivals.push_back({"timed", time(s.timed)});
    measure(state, time(s.lib), rivals);
}

// The library's batched calls on the same photons: call(map) by tree walk, and beside it on RT
// cores with an IAS and with a GAS.
struct Routes {
    Lib walk, rt, rt_gas;
    Routes(Dist dist, uint32_t n, Radii radii)
        : walk(*last<Deposits>(dist, n)), rt(*last<Deposits>(dist, n), CSK_GPU_ACCEL_IAS),
          rt_gas(*last<Deposits>(dist, n), CSK_GPU_ACCEL_GAS) {
        for (Lib* side : {&walk, &rt, &rt_gas})
            side->build(radii, fixed_radius(dist, n, kFound));
    }
};
template <class Of, class F> void routes(benchmark::State& state, Of const& of, F const& call) {
    auto const time = [&](auto const& side) {
        return [&] { return seconds([&] { call(side.map); }); };
    };
    measure(state, time(of.walk), {{"rt", time(of.rt)}, {"rt_gas", time(of.rt_gas)}});
}

void pick(benchmark::State& state, Dist dist, uint32_t n, Radii radii) {
    Array<Query> const& at = last<Frame<Query>>(dist, 0.0f)->q;
    Array<uint32_t> index(kPixels);
    Array<float> scale(kPixels);
    csk::GpuQueries q;
    q.x = &at.get()->x.x;
    q.x_stride = sizeof(Query);
    q.count = kPixels;
    csk::GpuPickDesc d;
    d.energy = {offsetof(Flux, flux), 3, {0.2722f, 0.6741f, 0.0537f, 0.0f}}; // ACEScg
    d.u = &at.get()->u;
    d.u_stride = sizeof(Query);
    d.index = index.get();
    d.scale = scale.get();
    routes(state, *last<Routes>(dist, n, radii),
           [&](csk::PhotonMap const& map) { check_gpu(map.pick(q, d)); });
}

// Finds every pair of a pixel, or a camera ray, and a photon it finds.
template <class Q> void find(benchmark::State& state, Dist dist, uint32_t n, Radii radii) {
    Array<Q> const& at = last<Frame<Q>>(dist, 0.0f)->q;
    csk::GpuPairs pairs(gpu());
    uint64_t found = 0;
    auto const use = [&](uint32_t, uint32_t) { found += pairs.view().count; };
    routes(state, *last<Routes>(dist, n, radii), [&](csk::PhotonMap const& map) {
        found = 0;
        if constexpr (std::is_same_v<Q, RayQuery>) {
            check_gpu(map.find_pairs(csk::GpuRayQueries(at.get(), kPixels), pairs, use));
        } else {
            csk::GpuQueries q;
            q.x = &at.get()->x.x;
            q.x_stride = sizeof(Query);
            q.count = kPixels;
            check_gpu(map.find_pairs(q, pairs, use));
        }
    });
    state.counters["found"] = static_cast<double>(found) / kPixels;
}

// Beams: a build from arrays in device memory, and every pair of a camera ray and a beam it meets.
struct BeamMap {
    csk::BeamMap map;
    BeamMap(csk::BeamArrays<csk::RgbBeam> const& in, CSKGpuAccel accel)
        : map(gpu(), desc<csk::BeamMapDesc>(accel)), in_(in) {
        build();
    }
    double build() {
        return seconds([&] { check_gpu(map.build(in_)); });
    }

  private:
    csk::BeamArrays<csk::RgbBeam> in_;
};
struct BeamRoutes {
    Array<csk::beam::Header> headers;
    Array<csk::RgbBeam> records;
    csk::BeamArrays<csk::RgbBeam> in;
    BeamMap walk, rt, rt_gas;
    explicit BeamRoutes(uint32_t n)
        : headers(beams(n)), records(std::vector<csk::RgbBeam>(n, kBeam)),
          in{headers.get(), records.get(), nullptr, n}, walk(in, CSK_GPU_ACCEL_NONE),
          rt(in, CSK_GPU_ACCEL_IAS), rt_gas(in, CSK_GPU_ACCEL_GAS) {}
};
void build_beams(benchmark::State& state, uint32_t n) {
    BeamRoutes m(n);
    measure(state, [&] { return m.walk.build(); },
            {{"rt", [&] { return m.rt.build(); }}, {"rt_gas", [&] { return m.rt_gas.build(); }}});
}
void find_beams(benchmark::State& state, uint32_t n) {
    Array<csk::beam::Query> const at(image_windows(kTileWidth, kTileHeight));
    csk::GpuBeamQueries q;
    q.queries = reinterpret_cast<CSKBeamQuery const*>(at.get());
    q.count = kPixels;
    csk::GpuPairs pairs(gpu());
    uint64_t found = 0;
    routes(state, *last<BeamRoutes>(n), [&](csk::BeamMap const& map) {
        found = 0;
        check_gpu(
            map.find_pairs(q, pairs, [&](uint32_t, uint32_t) { found += pairs.view().count; }));
    });
    state.counters["found"] = static_cast<double>(found) / kPixels;
}

// A CPU map's Knn build from a filled pass on all CPUs, and beside it the same build with the
// device finding the radii.
void build_cpu(benchmark::State& state, Dist dist, uint32_t n) {
    auto const in = last<Deposits>(dist, n);
    csk::Device const dev(csk::DeviceDesc{});
    csk::PhotonDeposits<csk::RgbPhoton> const pass(dev, {.capacity = n});
    csk::PhotonMapDesc with_gpu;
    with_gpu.knn_device = gpu().get();
    csk::PhotonMap alone(dev), helped(dev, with_gpu);
    auto const time = [&](csk::PhotonMap& map) {
        return [&] {
            fill(pass, *in, false);
            bool ok = false;
            double const t =
                seconds([&] { ok = map.build(pass, csk::Radius::knn(kFound, kSceneRadius)); });
            check(ok, "the build failed");
            return t;
        };
    };
    measure(state, time(alone), {{"knn_device", time(helped)}});
}

template <class F> void add(std::string const& name, F const& f) {
    bench::add("gpu/" + name, [f](benchmark::State& state) {
        gpu(); // sets up the pool
        f(state);
        check(cudaGetLastError());
    });
}

[[maybe_unused]] bool const registered = [] {
    benchmark::AddCustomContext("cuBQL", CSK_BENCH_CUBQL);
    for (uint32_t n : {100000u, 1000000u})
        add("store/n:" + std::to_string(n), [=](benchmark::State& s) { store(s, n); });
    for (Dist dist : {kFloor, kVolume})
        for (uint32_t n : {10000u, 100000u, 1000000u}) {
            add("build/global" + at(dist, n),
                [=](benchmark::State& s) { build<kOne>(s, dist, n); });
            add("build/knn" + at(dist, n), [=](benchmark::State& s) { build<kOwn>(s, dist, n); });
            add("build/timed" + at(dist, n), [=](benchmark::State& s) { build_timed(s, dist, n); });
        }
    for (Dist dist : {kFloor, kVolume})
        for (uint32_t n : {100000u, 1000000u}) {
            for (uint32_t found : {kFound, 4 * kFound})
                add("gather/global" + at(dist, n) + "/found:" + std::to_string(found),
                    [=](benchmark::State& s) { lookups<kOne, Query>(s, dist, n, found); });
            std::string const of = at(dist, n) + "/found:" + std::to_string(kFound);
            add("gather/knn" + of,
                [=](benchmark::State& s) { lookups<kOwn, Query>(s, dist, n, kFound); });
            add("gather/knn_clipped" + of,
                [=](benchmark::State& s) { lookups<kClipped, Query>(s, dist, n, kFound); });
            if (dist == kVolume)
                add("rays/knn" + at(dist, n),
                    [=](benchmark::State& s) { lookups<kOwn, RayQuery>(s, dist, n, kFound); });
            for (Radii radii : {kOne, kOwn}) {
                std::string const to = std::string("/") + kRadiiName[radii] + at(dist, n);
                add("pick" + to, [=](benchmark::State& s) { pick(s, dist, n, radii); });
                add("find" + to, [=](benchmark::State& s) { find<Query>(s, dist, n, radii); });
                if (dist == kVolume)
                    add("find_rays" + to,
                        [=](benchmark::State& s) { find<RayQuery>(s, dist, n, radii); });
            }
            add("cpu_build/knn" + at(dist, n), [=](benchmark::State& s) { build_cpu(s, dist, n); });
        }
    for (uint32_t n : kBeams) {
        add("beams/build/n:" + std::to_string(n), [=](benchmark::State& s) { build_beams(s, n); });
        add("beams/find/n:" + std::to_string(n), [=](benchmark::State& s) { find_beams(s, n); });
    }
    return true;
}();

} // namespace gpu_bench
