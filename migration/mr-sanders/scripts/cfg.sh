#!/bin/bash
# cfg.sh SRC BUILD OPENPGL_SRC [cmake args]: a Release GPU build of mr-sanders, offline (DEPS, default the probe's
# deps; OSL), OpenPGL from OPENPGL_SRC and, where SRC pins CausticsKit, CausticsKit from CSK_PIN once pin.sh passes.
set -e
W=$1; D=$2; PGL=$3; shift 3
PIN=${CSK_PIN:-$HOME/Documents/oc-work/oc-pin} rc=0
pin=$("$(dirname "$0")/pin.sh" "$W" "$PIN") || rc=$?
[ -z "$pin" ] || echo "$pin"
case $rc in 0) name=${pin#"pin: $W "}; name=${name%% *}; set -- -DFETCHCONTENT_SOURCE_DIR_${name^^}="$PIN" "$@";; 2) ;; *) exit 1;; esac
DEPS=${DEPS:-$HOME/Documents/pg-work/ms-gprobe/build/_deps}
OSL=${OSL:-$HOME/.cache/sanders-toolchain/osl-1.15.6.0-b8avx2-optix-llvm20-oiio32}
cmake -S $W -B $D -DCMAKE_BUILD_TYPE=Release -DSANDERS_ENABLE_CUDA=ON -DSANDERS_BUILD_TESTS=OFF \
  -DOSL_DIR=$OSL/lib/cmake/OSL -DSANDERS_OSL_PREFIX=$OSL -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_ARGPARSE=$DEPS/argparse-src -DFETCHCONTENT_SOURCE_DIR_EMBREE=$DEPS/embree-src \
  -DFETCHCONTENT_SOURCE_DIR_MINIPLY=$DEPS/miniply-src -DFETCHCONTENT_SOURCE_DIR_OPENPGL=$PGL \
  -DFETCHCONTENT_SOURCE_DIR_OPENQMC=$DEPS/openqmc-src -DFETCHCONTENT_SOURCE_DIR_OPTIX=$DEPS/optix-src \
  -DFETCHCONTENT_SOURCE_DIR_TINYOBJLOADER=$DEPS/tinyobjloader-src -DFETCHCONTENT_SOURCE_DIR_TRACY=$DEPS/tracy-src "$@"
