#!/bin/bash
# aov_arms.sh BIN OUT DEV SPP K0 K1 [ARMS]: water-caustic's AOV variant (wc/water_caustic_aov.sand) at
# 128x128, clamp_indirect 0.005, seeds K0..K1, each run in its own OUT/<DEV>_<ARM>/s<k>/, where its
# AOVs land (they follow the cwd). Scene and frozen field under VOL (default ~/Documents/pg-work/gprobe-runs/vol).
# Arms: U unguided; S, V, SV guided by the field. DEV gpu is GPUS (default the 4070), one host thread; WRAP prefixes
# each render. A seed that failed, fell back (its device, or guiding) or was interrupted moves to OUT/<DEV>_<ARM>.failed/
# and the run exits 1; a rerun renders the seeds without a good log. BIN is mr-sanders 81275e4 or later, whose
# options.guiding takes off and on (a bool before).
set -u
BIN=$(realpath "$1") OUT=$(realpath -m "$2") DEV=$3 SPP=$4 K0=$5 K1=$6 ARMS=${7:-U S} fail=0
HERE=${VOL:-$HOME/Documents/pg-work/gprobe-runs/vol}
SC=${SCENE:-$HERE/wc/water_caustic_aov.sand}
FIELD=$(ls $HERE/learn/water_caustic_720/fields/field_*.bin 2>/dev/null | tail -1)
export CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02}
J=2; [ $DEV = gpu ] && J=1
ok() {  # ok DIR ARM: the render finished on its device, guided by the frozen field unless ARM is U
  grep -q 'render done in' $1/log 2>/dev/null &&
    ! grep -q 'failed on\|illegal\|on the CPU\|does not guide\|rendering unguided\|not a field\|nothing is written\|interrupted - writing partial render' $1/log &&
    { [ $2 = U ] || grep -q 'frozen field' $1/log; }
}
for k in $(seq $K0 $K1); do
  for a in $ARMS; do
    d=$OUT/${DEV}_$a/s$k; mkdir -p $d
    ok $d $a && continue
    env=(); g=off
    case $a in SV) env=(PG_FIELD_IN=$FIELD); g=on ;;
               V) env=(PG_FIELD_IN=$FIELD PG_GUIDE_PARTS=volume); g=on ;;
               S) env=(PG_FIELD_IN=$FIELD PG_GUIDE_PARTS=surface); g=on ;; esac
    r=0; (cd $d && env "${env[@]}" ${WRAP:-} nice -n 19 $BIN $SC -dw -r 128 128 -s $SPP -v 2 -j $J \
      --set options.device $DEV --set options.guiding $g --set options.min_samples 0 \
      --set options.seed $((k * 65536)) --set options.clamp_indirect 0.005 ${EXTRA:-} \
      -o beauty.exr > log 2>&1) || { echo "FAIL $DEV $a $k"; r=1; }
    [ $r = 1 ] || ok $d $a || { echo "FALLBACK $DEV $a $k"; r=1; }
    [ $r = 0 ] || { fail=1; f=$OUT/${DEV}_$a.failed/s$k; mkdir -p ${f%/*}; rm -rf $f; mv $d $f; }
  done
done
echo "$DEV done"
exit $fail
