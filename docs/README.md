# CausticsKit documentation

New here? Read [Photon mapping in ten minutes](concepts/photon-mapping.md), run the
[quickstart](getting-started/quickstart.md), then follow the
[tutorial](tutorials/path-tracer.md). Everything else can wait until you need it.

## Getting started

- [Installing](getting-started/install.md): requirements, CMake, build options, the GPU build.
- [Quickstart](getting-started/quickstart.md): build the examples and read the smallest one.

## Concepts

- [Photon mapping in ten minutes](concepts/photon-mapping.md): what a photon map is and why a
  path tracer wants one.
- [How CausticsKit fits in your renderer](concepts/overview.md): what you write, what the library
  does, and the objects you will meet.
- [Glossary](concepts/glossary.md): the terms these pages use.

## Tutorial

- [Caustics in your path tracer](tutorials/path-tracer.md): from a working path tracer to
  converging caustics, one step at a time.

## Guides

Each guide covers one task and assumes you have finished the tutorial.

Everyday use:

- [Choosing a radius](guides/radius.md)
- [Threads, memory and errors](guides/threads-memory-errors.md)
- [Troubleshooting](guides/troubleshooting.md): the image is wrong, and what to check.

Features:

- [Guided emission](guides/guiding.md): aim photons where the camera needs them.
- [Glossy caustics with MIS](guides/mis.md): share light between photons and path tracing.
- [Volumes](guides/volumes.md): caustics in fog, with volume photons or photon beams.
- [Motion blur](guides/motion-blur.md)
- [Spectral rendering](guides/spectral.md)
- [Interactive rendering](guides/interactive.md)

GPU:

- [GPU rendering](guides/gpu.md): photons that never leave the device.
- [Several devices](guides/multi-device.md): build on one device, look up on others.

<a id="methods"></a>Methods built on the library:

- [Stochastic progressive photon mapping](guides/sppm.md)
- [Vertex connection and merging](guides/vcm.md)
- [Unified points, beams and paths](guides/upbp.md)
- [Metropolis photon tracing](guides/metropolis.md)

## Reference

- [API reference](reference/api.md): every public type and function, by topic.
- [Conventions](reference/conventions.md): what each number means, exactly.
- [GPU reference](reference/gpu.md): device memory, acceleration structures, OptiX programs.
- [Determinism](reference/determinism.md): what is bitwise reproducible.
- [References](reference/references.md): the papers and code the library follows.

## Performance

- [Performance](performance.md): what builds and lookups cost, and which options are fast.

## Development

- [Testing](development/testing.md): the test suites and how to run them.
- Figures: `python3 docs/images/render.py build/bin` renders the images of these pages again
  from the examples. It needs NumPy and Pillow. `python3 docs/images/plot.py` draws the chart
  of the performance page again from its table. It needs Matplotlib.
- [Contributing](../CONTRIBUTING.md)
