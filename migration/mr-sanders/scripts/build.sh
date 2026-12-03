#!/bin/bash
# build.sh BUILD [JOBS]: every OptiX module first (their edges do not propagate), then the renderer. A build whose
# OpenCaustics comes from a source dir runs pin.sh on it first.
set -e
D=$1; J=${2:-12}
P=$(sed -n 's/^FETCHCONTENT_SOURCE_DIR_OPENCAUSTICS:[A-Z]*=//p' "$D/CMakeCache.txt")
[ -z "$P" ] || "$(dirname "$0")/pin.sh" "$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$D/CMakeCache.txt")" "$P"
ulimit -v 8000000
T=$(cmake --build $D --target help | grep -o 'sanders_optix_[a-z_]*' | sort -u | tr '\n' ' ')
cmake --build $D --target $T -j$J
cmake --build $D --target sanders-render -j$J
