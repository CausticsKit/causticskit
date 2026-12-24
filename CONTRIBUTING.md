# Contributing

Bug reports, questions and pull requests are welcome on
[GitHub](https://github.com/CausticsKit/causticskit/issues).

## Pull requests

- Format the code with `clang-format`. The style is in `.clang-format`.
- Cite the source of each method in the code: a paper and section, or a codebase and file.
  Mark a heuristic that has no source as one.
- The core headers are C++17 and must also compile as CUDA device code. The runtime is C++20,
  and the C API is C99.
- Add a test for what you change, and run the tests below.

## Tests

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build -LE 'consumer|consistency'   # unit tests, examples and GPU tests
ctest --test-dir build -L consistency               # whole renders against a reference (slow)
ctest --test-dir build -L consumer                  # install and link tests (slow)
```

[Testing](docs/development/testing.md) describes each suite, the sanitizer builds and the GPU
tests.

## License

CausticsKit is dual-licensed under Apache-2.0 OR MIT. Unless you state otherwise, any
contribution you submit is licensed under both, with no additional terms. Sign off each commit
with `git commit -s`, which certifies the
[Developer Certificate of Origin](https://developercertificate.org/).

A new dependency must have a permissive licence. Code ported from another project keeps its
notice in `NOTICE`.
