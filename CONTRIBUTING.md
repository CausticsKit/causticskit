# Contributing

## License and sign-off

CausticsKit is dual-licensed under Apache-2.0 OR MIT. Unless you state otherwise,
any contribution you submit is licensed under both, with no additional terms.

Every commit carries a `Signed-off-by:` line (`git commit -s`), certifying the
[Developer Certificate of Origin 1.1](https://developercertificate.org/): that you wrote
the change or otherwise have the right to submit it under these licenses.

New dependencies must have a permissive license; nothing copyleft. Code ported from
another project keeps its notice in `NOTICE`.

## Conventions

- `clang-format` (`.clang-format`) and `clang-tidy` (`.clang-tidy`).
- Every method cites its source in the code: a paper and section, or a codebase and
  file. A heuristic with no source is marked as such.
- Comments say only what the code does not: concise, nothing that narrates it.
- Public core headers are C++17 and compile for CUDA (`CSK_HD`); the runtime is C++20;
  the C API is C99.
- Each commit is reviewed independently before it lands.

## Tests

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build -LE 'consumer|consistency'   # unit tests
ctest --test-dir build -L consistency               # cskref's statistical gates (slow; CI runs them in Release)
ctest --test-dir build -L consumer                  # install and link tests (slow)
```

`docs/testing.md` says how to run the sanitizer, GPU and fuzzing lanes.
