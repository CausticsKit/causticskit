#!/bin/bash
# arms.sh OUT SCENE W H SPP SEEDS ARM=BIN:DEVICE:GUIDING[:extra --set pairs]... : seed images OUT/<arm>/s<k>.exr, seeds k*65536.
# GPU arms on the 4070 unless GPUS is set (CUDA_VISIBLE_DEVICES); a run with a device fallback or warning is flagged.
# WRAP prefixes each render (e.g. a lock).
set -u
OUT=$1 S=$(realpath "$2") W=$3 H=$4 SPP=$5 N=$6; shift 6
for k in $(seq 1 $N); do
  for a in "$@"; do
    tag=${a%%=*}; IFS=: read -r bin dev g extra <<< "${a#*=}"
    d=$OUT/$tag; mkdir -p $d
    [ -f $d/s$k.exr ] && continue
    ( cd $d && CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02} ${WRAP:-} $bin $S -dw -r $W $H -s $SPP -v 2 \
        --set options.device $dev --set options.guiding $g --set options.seed $((k * 65536)) ${extra:-} -o s$k.exr > s$k.log 2>&1 ) \
      || echo "FAIL $tag $k"
    grep -v 'double precision' $d/s$k.log | grep -qi 'failed on\|on the CPU\|warn' && echo "WARN $tag $k: $(grep -v 'double precision' $d/s$k.log | grep -i 'failed on\|on the CPU\|warn' | head -2)"
  done
done
