#!/bin/bash
# aov_arms.sh BIN OUT DEV SPP K0 K1 [ARMS]: water-caustic's AOV variant (wc/water_caustic_aov.sand) at
# 128x128, clamp_indirect 0.005, seeds K0..K1, each run in its own OUT/<DEV>_<ARM>/s<k>/, where its
# AOVs land (they follow the cwd). Scene and frozen field under VOL (default ~/Documents/pg-work/gprobe-runs/vol).
# Arms: U unguided; S, V, SV guided by the field. DEV gpu is GPUS (default the 4070), one host thread; WRAP prefixes
# each render.
set -u
BIN=$(realpath "$1") OUT=$(realpath -m "$2") DEV=$3 SPP=$4 K0=$5 K1=$6 ARMS=${7:-U S}
HERE=${VOL:-$HOME/Documents/pg-work/gprobe-runs/vol}
SC=${SCENE:-$HERE/wc/water_caustic_aov.sand}
FIELD=$(ls $HERE/learn/water_caustic_720/fields/field_*.bin 2>/dev/null | tail -1)
export CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02}
J=2; [ $DEV = gpu ] && J=1
for k in $(seq $K0 $K1); do
  for a in $ARMS; do
    d=$OUT/${DEV}_$a/s$k; mkdir -p $d
    grep -q 'render done' $d/log 2>/dev/null && continue
    env=(); g=false
    case $a in SV) env=(PG_FIELD_IN=$FIELD); g=true ;;
               V) env=(PG_FIELD_IN=$FIELD PG_GUIDE_PARTS=volume); g=true ;;
               S) env=(PG_FIELD_IN=$FIELD PG_GUIDE_PARTS=surface); g=true ;; esac
    (cd $d && env "${env[@]}" ${WRAP:-} nice -n 19 $BIN $SC -dw -r 128 128 -s $SPP -v 2 -j $J \
      --set options.device $DEV --set options.guiding $g --set options.min_samples 0 \
      --set options.seed $((k * 65536)) --set options.clamp_indirect 0.005 ${EXTRA:-} \
      -o beauty.exr > log 2>&1) || echo "FAIL $DEV $a $k"
    if grep -q 'failed on\|on the CPU\|does not guide\|rendering unguided\|not a field\|nothing is written' $d/log ||
       { [ $a != U ] && ! grep -q 'frozen field' $d/log; }; then
      echo "FALLBACK $DEV $a $k"; mv $d/beauty.exr $d/beauty.fallback.exr
    fi
  done
done
echo "$DEV done"
