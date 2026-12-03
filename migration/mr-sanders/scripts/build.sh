#!/bin/bash
# build.sh BUILD [JOBS]: every OptiX module first (their edges do not propagate), then the renderer.
set -e
D=$1; J=${2:-12}
ulimit -v 8000000
T=$(cmake --build $D --target help | grep -o 'sanders_optix_[a-z_]*' | sort -u | tr '\n' ' ')
cmake --build $D --target $T -j$J
cmake --build $D --target sanders-render -j$J
