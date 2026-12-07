#!/usr/bin/env bash
# cg.sh OUT SCENE W H SPP NAME=BIN...: each binary's render-worker instructions under callgrind (Ir inclusive of FN,
# default RenderEngine::worker_loop_, so the main thread's clock polling is left out; mr-sanders 230e2ac's measure),
# one CPU thread, seed 5, into OUT/NAME.{cg,exr,log}; then each arm's Ir against the first's and whether its image is
# the first's. EXTRA adds render arguments; WRAP prefixes each run.
set -u
OUT=$(realpath -m "$1") S=$(realpath "$2") W=$3 H=$4 SPP=$5; shift 5
FN=${FN:-RenderEngine::worker_loop_}
mkdir -p "$OUT"
for a in "$@"; do
  n=${a%%=*} b=$(realpath "${a#*=}")
  (cd "$OUT" && rm -f $n.exr $n.cg && ${WRAP:-} valgrind --tool=callgrind --callgrind-out-file=$n.cg "$b" "$S" -dw \
     -r $W $H -s $SPP -v 1 -j 1 --set options.device cpu --set options.seed 5 ${EXTRA:-} -o $n.exr > $n.log 2>&1) \
    || echo "FAIL $n"
done
ir0= h0=
for a in "$@"; do
  n=${a%%=*}
  ir=$(callgrind_annotate --inclusive=yes --threshold=100 "$OUT/$n.cg" 2>/dev/null | grep -m1 -F "$FN(" |
       awk '{gsub(",", "", $1); print $1}')
  h=$(iinfo --hash "$OUT/$n.exr" 2>/dev/null | sed -n 's/.*SHA-1: *//p')
  : ${ir0:=$ir} ${h0:=$h}
  echo "$n Ir ${ir:-none} $(awk -v a="$ir" -v b="$ir0" 'BEGIN { if (a && b) printf "%+.3f%%", (a / b - 1) * 100 }')" \
       "image $([ -n "$h" ] && [ "$h" = "$h0" ] && echo identical || echo differs)"
done
