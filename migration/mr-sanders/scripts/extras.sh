#!/usr/bin/env bash
# extras.sh DEV OUT BIN [extra args...]: the caustic renders bitid1.sh lacks, at 16 spp (two photon passes: the guide's
# update and per-pass maps) and seed 5, into OUT/<scene>: surface caustics on teapot-full, test_transp_split and
# classroom (CLASSROOM, default ~/blend-corpus/exp/classroom_night/classroom_night.sand; b7's classroom fails at
# 230e2ac), water-caustic at 4 photons a sample, timed photons (mb_sphere, mb_track), timed beams (beam_mb_soft) and
# photons through an atmosphere (nf_on), from CW (default ~/Documents/caustics-work). Scenes from SCENES (default
# scenes/). Exits 1 if any render failed (r.sh).
set -u
DEV=$1 OUT=$2 B=$3 fail=0; shift 3
H=$(cd "$(dirname "$0")" && pwd); SC=${SCENES:-scenes} CW=${CW:-$HOME/Documents/caustics-work}
CL=${CLASSROOM:-$HOME/blend-corpus/exp/classroom_night/classroom_night.sand}
on="--set options.surface_caustics true"
x() { local n=$1 s=$2; shift 2; $H/r.sh $B $DEV $s $OUT/$n -s 16 --set options.seed 5 "$@" || fail=1; }
x teapot-full       $SC/teapot-full.sand       -r 192 108 $on "$@"
x test_transp_split $SC/test_transp_split.sand -r 192 108 $on "$@"
x classroom         $CL                        -r 480 270 $on "$@"
x water-caustic     $SC/water-caustic.sand     -r 256 256 --set options.caustic_photons_per_spp 4 "$@"
x mb_sphere         $CW/solver/review/scenes/mb_sphere.sand "$@"
x mb_track          $CW/solver/review/scenes/mb_track.sand "$@"
x beam_mb_soft      $CW/solver/review/p2r1/scenes/beam_mb_soft.sand "$@"
x nf_on             $CW/exp/atm/nf_on.sand     -r 256 256 "$@"
exit $fail
