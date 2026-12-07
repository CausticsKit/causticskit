#!/usr/bin/env bash
# bitid1.sh DEV OUT BIN [extra args...]: main's bit-identity set (the caustics and ray-diff commits' scenes and
# settings, seed 5; 29 renders) with one binary into OUT/<scene>, so a base renders once; cmp.py compares two.
# Scenes from SCENES (default scenes/), the review scenes and volc from CW (default ~/Documents/caustics-work).
# Exits 1 if any render failed (r.sh).
set -u
DEV=$1 OUT=$2 B=$3 fail=0; shift 3
H=$(cd "$(dirname "$0")" && pwd); SC=${SCENES:-scenes} CW=${CW:-$HOME/Documents/caustics-work}
RS=$CW/solver/review/scenes
for s in _misc_teapot test_dispersion demo_fog_noise demo_vdb_fog_overlap demo_fog demo_chromatic_fog \
         demo_procedural_volume demo_volume_motion_blur demo_glass_in_fog test_vdb_volume \
         demo_overlapping_volumes caustic-beam-test water-caustic _misc_caustic volumetric-caustic \
         demo_aovs demo_osl_glass demo_hair demo_fast_gi test_image demo_osl_network test_transp_split; do
  sp=8; [ $s = demo_volume_motion_blur ] && sp=4
  on=""; case $s in _misc_teapot|test_dispersion|demo_hair|demo_osl_glass) on="--set options.surface_caustics true";; esac
  $H/r.sh $B $DEV $SC/$s.sand $OUT/$s -r 192 108 -s $sp --set options.seed 5 $on "$@" || fail=1
done
$H/r.sh $B $DEV $CW/exp/volc/volc.sand $OUT/volc -r 192 108 -s 8 --set options.seed 5 "$@" || fail=1
for s in aovmix aovmix_soft misc_aov; do
  $H/r.sh $B $DEV $RS/$s.sand $OUT/$s -r 160 160 -s 8 --set options.seed 5 "$@" || fail=1
done
for s in _misc_caustic water-caustic caustic-beam-test; do
  $H/r.sh $B $DEV $SC/$s.sand $OUT/${s}_mp -r 128 96 -s 64 --set options.seed 5 "$@" || fail=1
done
exit $fail
