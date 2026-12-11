# Testing

These lanes need more than `CONTRIBUTING.md`'s ctest runs.

## Sanitizers

- ASan and UBSan: `-DCAUSTICSKIT_ENABLE_SANITIZERS=ON`.
- TSan: `-DCAUSTICSKIT_ENABLE_TSAN=ON -DCAUSTICSKIT_TASKING=HOST
  -DCAUSTICSKIT_ENABLE_BEAMS=OFF`, the GPU off: libtbb, libembree and libcuda are not
  instrumented, so the parallel tests run on a `std::thread` dispatcher, without beams.

Both run `ctest -LE 'consumer|consistency'`, as CI does. Neither builds `csk_fault_tests`,
which replaces `operator new` as the sanitizers do.

## GPU tests

With `CAUSTICSKIT_ENABLE_GPU`, ctest runs the GPU tests (label `gpu`), which skip where no
CUDA device is visible. Pin GPUs by UUID: CUDA numbers them fastest first, not in
`nvidia-smi`'s order (`conventions.md`, "Devices and calls").

```sh
nvidia-smi -L                       # each GPU's UUID, GPU-...
CUDA_VISIBLE_DEVICES=GPU-<uuid> ctest --test-dir build -L gpu
```

The `TwoGpus` tests need two visible (`CUDA_VISIBLE_DEVICES=GPU-<a>,GPU-<b>`). Under ASan,
CUDA starts only with `ASAN_OPTIONS=protect_shadow_gap=0`, which ctest sets.

Two tests skip unless a variable is set, and each needs its GPU to itself:

- `CSK_TEST_STICKY_FAULT=1 ctest --test-dir build -R GpuFault` faults the GPU on purpose
  (Xid 31 in the kernel log), then checks that later calls fail and every object releases.
- `CSK_TEST_MEMORY_HOG=1 ctest --test-dir build -R GpuDevice.AutoRefusesWhereNoMoreThan256MiBIsFree`
  takes the GPU's free memory, then checks that `CSK_MEMORY_BUDGET_AUTO` refuses.

compute-sanitizer runs memcheck with its leak check, then initcheck, leaving out the tests
that call OptiX. The tests that make CUDA errors on purpose run apart, with API error
reports off:

```sh
D='*LeavesAnErrorNotItsOwn*:*ConsumesItsOwnCudaError*:*UploadsWithNothingToCopyMakeNoCudaCall*'
for t in csk_gpu_tests csk_gpu_internal_tests; do
  for tool in 'memcheck --leak-check full' initcheck; do
    S="compute-sanitizer --tool $tool --error-exitcode 99"
    $S build/bin/$t "--gtest_filter=-*Optix*:GpuPhotonMap.*:GpuBeamMap.*:GpuThreads.*:$D"
    $S --report-api-errors no build/bin/$t "--gtest_filter=$D"
  done
done
```

## Fuzzing

`fuzz/README.md` builds the libFuzzer targets, replays their inputs and fuzzes.
