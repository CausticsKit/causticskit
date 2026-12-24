# Installing

This page gets the library built and linked into your renderer. The short version is at the
top, and everything after it is for when you need more.

## The short version

Install the two dependencies with the line for your system, then add the library to your CMake
project.

| System | Command |
|---|---|
| Ubuntu 24.04 or later | `sudo apt install libtbb-dev libembree-dev` |
| macOS | `brew install tbb embree` |
| Arch | `sudo pacman -S onetbb embree` |

```cmake
include(FetchContent)
FetchContent_Declare(causticskit
    GIT_REPOSITORY https://github.com/CausticsKit/causticskit.git
    GIT_TAG v0.7.0)
FetchContent_MakeAvailable(causticskit)

target_link_libraries(my_renderer PRIVATE CausticsKit::runtime)
```

Your code then includes one header.

```cpp
#include <causticskit/causticskit.hpp>
```

## Requirements

| | Needed for | Version |
|---|---|---|
| CMake | building | 3.25 or later |
| C++ compiler | building the library | C++20: GCC 11, Clang 14, MSVC 2022 |
| C++ compiler | your code that includes the headers | C++17 |
| [oneTBB](https://github.com/uxlfoundation/oneTBB) | the library's worker threads | optional, see `CAUSTICSKIT_TASKING` |
| [Embree](https://github.com/RenderKit/embree) | photon beams in volumes | 4, optional, see `CAUSTICSKIT_ENABLE_BEAMS` |
| CUDA toolkit | the GPU build | 12 or later, optional |

If you want no dependencies at all, configure with
`-DCAUSTICSKIT_TASKING=HOST -DCAUSTICSKIT_ENABLE_BEAMS=OFF`. The library then runs its parallel
work on a task function you supply
([Threads, memory and errors](../guides/threads-memory-errors.md)), and photon beams are left
out. Photon maps on surfaces and in volumes do not need Embree.

On Windows, the release archives of [Embree](https://github.com/RenderKit/embree/releases) and
[oneTBB](https://github.com/uxlfoundation/oneTBB/releases) are the quickest route. Unpack both
and point CMake at them with `-Dembree_DIR=<embree>/lib/cmake/embree-<version>` and
`-DTBB_DIR=<tbb>/lib/cmake/tbb`. Add their DLL folders to `PATH` before you run anything.

## Three ways to use the library

### Inside your CMake project

`FetchContent`, as in the short version, or `add_subdirectory` on a copy of the repository.
The library's tests and examples are not built in this mode.

If your project already defines the targets `TBB::tbb` or `embree` before it adds CausticsKit,
the library links yours. Otherwise it looks for installed packages.

### As an installed package

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cmake --install build --prefix <dir>
```

```cmake
find_package(CausticsKit 0.7 REQUIRED CONFIG)          # with -DCMAKE_PREFIX_PATH=<dir>
target_link_libraries(my_renderer PRIVATE CausticsKit::runtime)
```

To require optional parts, name them as components. `find_package` then fails if the installed
build lacks them.

```cmake
find_package(CausticsKit 0.7 REQUIRED CONFIG COMPONENTS gpu beams)
```

### Without CMake

On Linux, compile against `<dir>/include` as C++17 and link the static library with the C++
compiler.

```sh
g++ -std=c++17 -I<dir>/include my_renderer.cpp -L<dir>/lib -lcausticskit -ltbb -lembree4
```

Leave out `-ltbb` or `-lembree4` if the library was built without them. Some distributions
install to `lib64`. A GPU build also needs `-lcudart -ldl -lrt -lpthread`.

## Checking the build

Built on its own, the repository also builds its examples and tests.

```sh
build/bin/example_path_tracer                         # writes path_tracer.pfm
ctest --test-dir build -LE 'consumer|consistency'     # unit tests and examples
```

The [quickstart](quickstart.md) continues from here.

## The GPU build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCAUSTICSKIT_ENABLE_GPU=ON
```

This needs the CUDA toolkit, version 12 or later. The OptiX headers are downloaded during
configuration. To use the headers of your own OptiX SDK (7.1 or later), set
`-DCAUSTICSKIT_OPTIX_INCLUDE=<sdk>/include`. Link `CausticsKit::gpu` in addition to
`CausticsKit::runtime`. An application must be built with the same CUDA major version as the
library. [GPU rendering](../guides/gpu.md) explains how to use it.

## Build options

| Option | Default | Meaning |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | Build a shared library instead of a static one. |
| `CAUSTICSKIT_TASKING` | `TBB` | With `HOST`, parallel work runs on the task function in `DeviceDesc::dispatch`, or on one thread if you give none. The library then needs oneTBB only for beams, where Embree uses it. |
| `CAUSTICSKIT_ENABLE_BEAMS` | `ON` | Photon beam maps, on the CPU and the GPU. They need Embree 4. The package component is `beams`. |
| `CAUSTICSKIT_ENABLE_GPU` | `OFF` | The GPU runtime and the target `CausticsKit::gpu`. The package component is `gpu`. |
| `CAUSTICSKIT_CUDA_ARCHITECTURES` | `75-virtual` | `CUDA_ARCHITECTURES` of the GPU runtime. |
| `CAUSTICSKIT_OPTIX_INCLUDE` | downloaded | Your own OptiX headers. |
| `CAUSTICSKIT_ISA_DISPATCH` | `ON` | Also compile the SIMD kernels for AVX2 and choose at run time. Turn it off if Clang needs `--target`. The configure step says so when it cannot build the variant. |
| `CAUSTICSKIT_API_NAMESPACE` | empty | Put every exported symbol in this namespace, so that two versions of the library can live in one process. Your code then writes `CSK_NAMESPACE_USE` once. |
| `CAUSTICSKIT_LIBRARY_NAME` | `causticskit` | The library's file name. With a namespace, the default is `causticskit_<namespace>`. |
| `CAUSTICSKIT_BUILD_TESTS`, `CAUSTICSKIT_BUILD_EXAMPLES`, `CAUSTICSKIT_INSTALL` | `ON` when built on its own | Tests, examples and install rules. |
| `CAUSTICSKIT_BUILD_BENCHMARKS` | `OFF` | The microbenchmarks in [`bench/`](../../bench/README.md). |
| `CAUSTICSKIT_ENABLE_SANITIZERS`, `CAUSTICSKIT_ENABLE_TSAN`, `CAUSTICSKIT_WARNINGS_AS_ERRORS` | `OFF` | For development ([Testing](../development/testing.md)). |
