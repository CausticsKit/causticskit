# Threads, memory and errors

A renderer traces photons on every core, has a fixed amount of memory, and must survive a
failed allocation. This page shows how the library behaves in each case and what your renderer
does about it. All three are settings or states of the `csk::Device`.

## Threads

### What you may call from where

| Call | Threads |
|---|---|
| `Block::push` | Any thread, but one thread at a time for each block |
| `csk::gather`, `csk::pick` and the other lookups | Any number of threads at once |
| `PhotonMap::build`, `clear`, `Guide::update` | One thread, while no lookup or push is running |

A render pass has a natural rhythm that fits these rules. All threads trace photons, one thread
builds, then all threads trace camera paths.

### Blocks

A store is filled through *blocks*. A block is a numbered slot in the store that one thread
fills at a time. The pattern is one block for each parallel task.

```cpp
util::parallel_for(blocks, [&](uint32_t b) {
    auto block = deposits.block(b);
    for (uint32_t i = b * block_size; i < (b + 1) * block_size; ++i)
        trace_photon(k, i, blocks * block_size, block);
});
```

A block buffers its photons and hands them to the store in batches, so threads do not contend.
The last batch is handed over when the block is destroyed. Every block must therefore be
destroyed, or flushed with `block.flush()`, before you call `build`.

The build reads the blocks in the order of their numbers. If each task always traces the same
photons into the same block, the map is identical on every run, whatever the number of threads
and whichever thread ran which task. Numbering blocks by thread would lose this.
[Determinism](../reference/determinism.md) lists what else is reproducible.

### The library's own threads

`build` is parallel. By default it runs on oneTBB with every core. To limit it, set the thread
count when you create the device.

```cpp
csk::DeviceDesc desc;
desc.threads = 8;            // 0, the default, means all
csk::Device dev{desc};
```

If your renderer has its own thread pool, the library can run on it instead. Give the device a
*dispatch* function. The library calls it with a task and a count, and your function runs
`task(task_user, i)` for every `i` below `count`, on any threads, and returns when all are done.

```cpp
csk::DeviceDesc desc;
desc.dispatch = [](void* user, uint32_t count, CSKTaskFunction task, void* task_user) {
    static_cast<MyPool*>(user)->parallel_for(count, [&](uint32_t i) { task(task_user, i); });
};
desc.dispatch_user = &my_pool;
```

A library built with `-DCAUSTICSKIT_TASKING=HOST` always works this way. Without a dispatch
function it runs on the calling thread.

## Memory

### The budget

A device has a memory budget, and every store and map it owns counts against it. By default the
budget is the machine's physical memory. If your process may use less, as in a container, set
your own in bytes.

```cpp
csk::DeviceDesc desc;
desc.memory_budget = int64_t{8} << 30;     // 8 GiB. 0 means unlimited.
csk::Device dev{desc};

dev.set_memory_budget(int64_t{4} << 30);   // change it later
```

A store sizes itself from the budget, so that its photons and the map built from them fit
together. You can also set a store's capacity yourself.

```cpp
csk::DepositsDesc desc;
desc.capacity = 10'000'000;                // photons
csk::PhotonDeposits<csk::RgbPhoton> deposits(dev, desc);
```

### When photons do not fit

A store that is full stops accepting photons. Pushes are then dropped, and the next `build`
returns false with the error `CSK_ERROR_CAPACITY` or `CSK_ERROR_OUT_OF_MEMORY`. Nothing crashes
and nothing is half built. The map is empty, and the store is empty and usable again.

The simplest response is to trace fewer photons per pass. Progressive rendering makes this
painless, because many small passes converge to the same image as fewer large ones.

If you want a fixed number of photons per pass regardless of memory, `run_passes` splits the
pass for you. You give it two functions. The first traces a range of the pass's photons, and the
second uses the map built from that range. The library calls them over consecutive ranges, and
when a build does not fit, it retries with half the range.

```cpp
auto trace = [&](uint64_t first, uint64_t last) { /* trace photons first to last - 1 */ };
auto use = [&](uint64_t first, uint64_t last) { /* gather from map.view<...>() */ };
if (!map.run_passes(deposits, photons_per_pass, csk::Radius::global(r0, alpha, k), trace, use))
    handle_error(dev);   // your function, see Errors below
```

Both functions run on the calling thread and may start parallel loops inside. After a split,
each call of `use` sees the photons of one range only. Sum what the lookups gather over all the
calls, and add what the path tracer itself renders once for the pass. With `Radius::knn`, a
photon's radius depends on all the other photons, so `run_passes` does not split and runs one
build.

### Watching memory

```cpp
double bytes = dev.stat("memory.bytes");     // held now
double budget = dev.stat("memory.budget");   // 0 if unlimited
```

`Device::stat` also reports build times, such as `"photon_map.build_seconds"`. The
[API reference](../reference/api.md) lists every name.

To observe or veto each allocation, set `DeviceDesc::memory` to a callback of the form
`bool(void* user, int64_t bytes, bool post)`. The library calls it before each allocation with
a positive number of bytes, and the callback returns false to refuse the allocation. It also
calls it after each release, with a negative number and `post` true.

## Errors

The library does not throw exceptions and does not abort. A call that fails returns false, or
an empty object, and records an error on the device.

```cpp
if (!map.build(deposits, csk::Radius::knn())) {
    std::string message;
    CSKError const code = dev.error(&message);
    std::fprintf(stderr, "photon map: %s\n", message.c_str());
    // render this pass without photons
}
```

`Device::error` returns the first error since you last asked, for the calling thread, and
clears it.

| Code | Meaning | What to do |
|---|---|---|
| `CSK_ERROR_UNKNOWN` | A failure with no code of its own | The message says what failed |
| `CSK_ERROR_INVALID_ARGUMENT` | A value was out of range | Fix the call |
| `CSK_ERROR_INVALID_OPERATION` | The call does not apply to this object or state | Fix the call |
| `CSK_ERROR_OUT_OF_MEMORY` | The budget or the allocator refused | Fewer photons, or a larger budget |
| `CSK_ERROR_CAPACITY` | A store outgrew its capacity | Fewer photons, or a larger capacity |
| `CSK_ERROR_UNSUPPORTED` | This build lacks the feature, or the library refuses the combination, such as a timed store with a radius other than `knn` | Check `dev.supports("beams")`, `"gpu"` or `"tbb"`, and read the message |
| `CSK_ERROR_VERSION_MISMATCH` | Headers and library come from different versions | Rebuild against matching headers |
| `CSK_ERROR_DEVICE` | A CUDA or OptiX call failed | The message names the call |

To hear about errors and warnings as they happen, set a callback when you create the device.

```cpp
csk::DeviceDesc desc;
desc.error = [](void*, CSKError, CSKSeverity severity, char const* message) {
    std::fprintf(stderr, "%s: %s\n", severity == CSK_SEVERITY_ERROR ? "error" : "warning",
                 message);
};
```

The callback can be called from several threads at once and must not throw.

If the device itself cannot be created, the `csk::Device` object is empty and converts to false.
`csk::Device().error(&message)` then gives the reason.

## Lifetimes

Every object is a reference-counted handle. Copying one is cheap and gives a second handle on
the same object. Each object keeps its device alive, so you can destroy them in any order.

A view, from `map.view<R>()`, is the exception. It is a plain struct of pointers into the map
and is valid only until that map is built again, cleared or destroyed.
