# Embree's SIMD headers

The headers of `common/simd` of Embree v4.4.1 (github.com/RenderKit/embree at
f590db83ef6559387df7f6d8725c34fb7acf851d) and those of `common/math` and `common/sys`
they include, unmodified, under `LICENSE.txt` (Apache-2.0; `common/simd/arm/sse2neon.h` is
MIT). No Embree install ships them, so the runtime's beam gather (`src/beam_gather.cpp`)
compiles against this copy, as Open PGL does against its own (`third-party/embreeSrc`).
Nothing here is installed.

To update, copy the same files from a newer Embree and change the commit here and in
`NOTICE`.
