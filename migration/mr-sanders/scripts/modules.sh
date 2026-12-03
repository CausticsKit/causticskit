#!/usr/bin/env bash
# modules.sh BUILD OUT [REF]: hash the device code a build embeds. OUT/files.sha256: every OptiX module (OptiX-IR and
# PTX), the device gate's PTX and the OSL bitcode, as built. OUT/ptx.sha256: those PTX and the plain CUDA kernels' PTX
# (cuobjdump -ptx of sanders_cuda's objects), each also with its .loc/.file lines stripped (*.noloc.ptx), which a moved
# header line changes. With REF, an earlier OUT, exits 1 unless both lists equal REF's. NOLOC=1 compares the *.noloc.ptx
# and the bitcode (built without line info) alone; the verdict names the OptiX-IR it leaves to --ir.
# modules.sh --ir REV OUT [REF]: the OptiX-IR, which -lineinfo ties to header line numbers, built without it: REV of
# the checkout this script is in is exported to OW/ir/src, one path for every arm, -lineinfo dropped from its Gpu.cmake,
# and only the OptiX modules built, in a fresh build dir, by cfg.sh and build.sh under HEAVY (a lock). OUT/ir.sha256
# hashes them; with REF, exits 1 unless equal. It refuses unless the checkout has no uncommitted tracked change and
# REV's tree is the one build.sh last built into BUILD (default OW/build-m2; BUILD/source.tree), which the other gate
# steps test; its verdict names REV.
set -euo pipefail
if [ "$1" = --ir ]; then
  OW=${OW:-$HOME/Documents/oc-work} HV=${HEAVY:-} C=$(cd "$(dirname "$0")/.." && pwd)
  REV=$(git -C "$C" rev-parse --verify "$2^{commit}") OUT=$(realpath -m "$3") REF=${4:+$(realpath "$4")}
  S=$OW/ir/src D=$OW/ir/build BD=${BUILD:-$OW/build-m2}
  [ -z "$(git -C "$C" status --porcelain --untracked-files=no)" ] ||
    { echo "modules.sh --ir: $C has uncommitted tracked changes; commit, build.sh, then --ir" >&2; exit 1; }
  [ "$(cat $BD/source.tree 2>/dev/null)" = "$(git -C "$C" rev-parse "$REV^{tree}")" ] &&
    [ $BD/source.tree -nt $BD/apps/sanders-render ] ||
    { echo "modules.sh --ir: $BD was not built by build.sh from ${REV:0:12}'s tree" >&2; exit 1; }
  rm -rf $S $D; mkdir -p $S "$OUT"
  # -m: every file newer than any object of the last arm.
  git -C "$C" archive $REV | tar -x -m -C $S
  sed -i 's/ -lineinfo$//' $S/cmake/Gpu.cmake
  ! grep -rq -e -lineinfo $S/CMakeLists.txt $S/cmake $S/src --include='*.cmake' --include=CMakeLists.txt ||
    { echo "modules.sh: $REV's CMake still sets -lineinfo" >&2; exit 1; }
  cd "$C"
  { echo "ir: $REV"; $HV scripts/cfg.sh $S $D ${OPENPGL_SRC:-$HOME/Documents/pg-work/openpgl-fluence-snap}
    TARGETS= $HV scripts/build.sh $D; } > "$OUT/ir.log" 2>&1
  cd $D
  sha256sum src/sanders/CMakeFiles/sanders_optix_*.dir/gpu/kernel/*.{optixir,ptx} > "$OUT/ir.sha256"
  [ -z "$REF" ] && exit 0
  rc=0; diff "$REF/ir.sha256" "$OUT/ir.sha256" || rc=1
  echo "modules --ir: ${REV:0:12} built, $OUT vs $REF, $(wc -l < "$OUT/ir.sha256") modules without -lineinfo:" \
       "$([ $rc = 0 ] && echo identical || echo DIFFER)"
  exit $rc
fi
B=$1 OUT=$(realpath -m "$2") REF=${3:+$(realpath "$3")}
mkdir -p "$OUT"
cd "$B"
K=src/sanders/CMakeFiles
sha256sum $K/sanders_optix_*.dir/gpu/kernel/*.{optixir,ptx} $K/sanders_device_gate.dir/gpu/kernel/*.ptx \
  src/sanders/gpu/rend_lib.bc > "$OUT/files.sha256"
cp $K/sanders_optix_*.dir/gpu/kernel/*.ptx $K/sanders_device_gate.dir/gpu/kernel/*.ptx "$OUT/"
for o in $K/sanders_cuda.dir/gpu/kernel/*.cu.o; do cuobjdump -ptx "$o" > "$OUT/$(basename "$o" .cu.o).cuobjdump.ptx"; done
cd "$OUT"
for p in $(ls *.ptx | grep -v '\.noloc\.ptx$'); do grep -v -E '^\s*\.(loc|file)\b' "$p" > "${p%.ptx}.noloc.ptx"; done
sha256sum *.ptx > ptx.sha256
[ -z "$REF" ] && exit 0
rc=0 what=""
if [ "${NOLOC:-0}" = 1 ]; then
  diff <(grep -h -e noloc -e rend_lib "$REF/ptx.sha256" "$REF/files.sha256") \
       <(grep -h -e noloc -e rend_lib ptx.sha256 files.sha256) || rc=1
  what=" (PTX without .loc/.file and the bitcode; OptiX-IR not compared, see --ir:$(
    grep -o '[a-z_]*\.optixir' files.sha256 | sed 's/^/ /' | tr -d '\n'))"
else
  diff "$REF/files.sha256" files.sha256 || rc=1
  diff "$REF/ptx.sha256" ptx.sha256 || rc=1
fi
echo "modules: $OUT vs $REF: $([ $rc = 0 ] && echo identical || echo DIFFER)$what"
exit $rc
