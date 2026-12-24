# Testing

This page is for people who change the library. Every test runs through `ctest`.

## Build and run

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build -LE 'consumer|consistency'   # unit tests, examples and GPU tests
ctest --test-dir build -L consistency               # whole renders against a reference (slow)
ctest --test-dir build -L consumer                  # install and link tests (slow)
```

The test programs are in `build/bin`. To run part of one, give it a GoogleTest filter.

```sh
build/bin/csk_tests --gtest_filter='PhotonMap.*'
```

The build uses an installed GoogleTest, or downloads one.

## The suites

| Suite | `ctest` label | What it checks |
|---|---|---|
| Unit tests | none | Single functions and objects, against exact answers |
| Examples | `examples` | Every program in `examples/` runs to its end |
| Consistency | `consistency` | Whole renders, compared statistically with a reference |
| Consumer | `consumer` | An installed library, found and linked by another CMake project |
| GPU | `gpu` | The GPU runtime on a CUDA device |

**Unit tests.** `csk_tests` covers the public API. `csk_internal_tests`, `csk_pass_tests`,
`csk_beams_tests` and `csk_fault_tests` reach into the library's sources, so they are built
only against a static library. `csk_fault_tests` makes memory allocations fail on purpose, and
the sanitizer builds leave it out. Where CMake finds a CUDA compiler, the build also compiles
every core header as device code, which needs no GPU.

**Examples.** The pages in `docs/` quote the examples. When you change an example, update the
pages that quote it.

**Consistency.** `cskref`, in `tests/cskref`, is a small CPU renderer written against the
public API. Each check renders one quantity with photons over many seeds and fails if the
average differs from a second answer, such as path tracing or an exact value, by more than the
noise explains. Run `build/bin/cskref` without arguments to list the modes.

**Consumer.** The test installs the library as a static and as a shared library, and builds a C
and a C++ program against each with `find_package`. It also loads two copies under different
namespaces into one program, and adds the source tree to a project that defines its own oneTBB
and Embree targets. In a GPU build on a machine without a GPU, set
`CSK_CONSUMER_NO_CUDA_DEVICE=1`.

## Sanitizers

| Build | Configure with |
|---|---|
| ASan and UBSan | `-DCAUSTICSKIT_ENABLE_SANITIZERS=ON` |
| TSan | `-DCAUSTICSKIT_ENABLE_TSAN=ON -DCAUSTICSKIT_TASKING=HOST -DCAUSTICSKIT_ENABLE_BEAMS=OFF` |

Run the first `ctest` line above in either build. The TSan build has no oneTBB, Embree or GPU
runtime.

## GPU tests

A build with `-DCAUSTICSKIT_ENABLE_GPU=ON` adds the tests with the label `gpu`. Each test skips
itself when it finds no CUDA device. CI has no GPU, so run these tests yourself after a change
to the GPU runtime or to a core header.

```sh
nvidia-smi -L                       # each GPU's UUID
CUDA_VISIBLE_DEVICES=GPU-<uuid> ctest --test-dir build -L gpu -LE consumer
```

Tests with `TwoGpus` in their names need two visible devices. `csk_optix_tests` runs its tests
up to three times: at OptiX's default optimisation level, at level 0 (`.O0`) and in OptiX's
validation mode (`.validation`).

Two tests run only when you ask, and each needs the GPU to itself.

```sh
CSK_TEST_STICKY_FAULT=1 ctest --test-dir build -R GpuFault              # faults the GPU on purpose
CSK_TEST_MEMORY_HOG=1 ctest --test-dir build -R GpuDevice.AutoRefuses   # takes all free GPU memory
```

Under ASan, CUDA starts only with `ASAN_OPTIONS=protect_shadow_gap=0`. `ctest` sets it. Set it
yourself when you run a test program directly.

## CI

CI is `.github/workflows/ci.yml`. It runs on pushes and pull requests to `main`. On Linux it
builds with GCC and Clang, runs both sanitizer builds, and compiles the GPU runtime with nvcc.
It also builds and tests on Windows and macOS. A change to Markdown files, `docs/`, the licence
files or `NOTICE` alone starts no CI. Almost every job treats warnings as errors, so configure
your own build with `-DCAUSTICSKIT_WARNINGS_AS_ERRORS=ON` to see them first.

## Benchmarks

The benchmarks in `bench/` time builds and lookups on the CPU and on a GPU.
[bench/README.md](../../bench/README.md) says how to build and run them.
