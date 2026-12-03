#!/usr/bin/env bash
# bitid.sh DEV OUT BIN_A BIN_B [extra args...]: main's bit-identity set (the caustics and ray-diff commits'
# scenes and settings, seed 5) with two binaries, into OUT/{a,b}/<scene>; then cmp.py a b. Scenes from SCENES
# (default scenes/), the review scenes and volc from CW (default ~/Documents/caustics-work).
set -u
DEV=$1 OUT=$2 A=$3 B=$4; shift 4
H=$(cd "$(dirname "$0")" && pwd); SC=${SCENES:-scenes} CW=${CW:-$HOME/Documents/caustics-work}
RS=$CW/solver/review/scenes
for s in _misc_teapot test_dispersion demo_fog_noise demo_vdb_fog_overlap demo_fog demo_chromatic_fog \
         demo_procedural_volume demo_volume_motion_blur demo_glass_in_fog test_vdb_volume \
         demo_overlapping_volumes caustic-beam-test water-caustic _misc_caustic volumetric-caustic \
         demo_aovs demo_osl_glass demo_hair demo_fast_gi test_image demo_osl_network test_transp_split; do
  sp=8; [ $s = demo_volume_motion_blur ] && sp=4
  on=""; case $s in _misc_teapot|test_dispersion|demo_hair|demo_osl_glass) on="--set options.surface_caustics true";; esac
  for b in a b; do
    bin=$A; [ $b = b ] && bin=$B
    $H/r.sh $bin $DEV $SC/$s.sand $OUT/$b/$s -r 192 108 -s $sp --set options.seed 5 $on "$@"
  done
done
for b in a b; do
  bin=$A; [ $b = b ] && bin=$B
  $H/r.sh $bin $DEV $CW/exp/volc/volc.sand $OUT/$b/volc -r 192 108 -s 8 --set options.seed 5 "$@"
  for s in aovmix aovmix_soft misc_aov; do
    $H/r.sh $bin $DEV $RS/$s.sand $OUT/$b/$s -r 160 160 -s 8 --set options.seed 5 "$@"
  done
  for s in _misc_caustic water-caustic caustic-beam-test; do
    $H/r.sh $bin $DEV $SC/$s.sand $OUT/$b/${s}_mp -r 128 96 -s 64 --set options.seed 5 "$@"
  done
done
python3 $H/cmp.py $OUT/a $OUT/b
