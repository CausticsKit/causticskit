#!/bin/bash
# arms.sh OUT SCENE W H SPP SEEDS ARM=BIN:DEVICE:GUIDING[:extra --set pairs]... : seed images OUT/<arm>/s<k>.exr, seeds k*65536.
# GUIDING is off, on or auto (true or false before mr-sanders 81275e4).
# GPU arms on the 4070 unless GPUS is set (CUDA_VISIBLE_DEVICES). A run that failed, fell back or was interrupted
# (r.sh's tests) fails the batch, its image renamed s<k>.exr.flagged so a rerun renders it again; other warnings print.
# WRAP prefixes each render (e.g. a lock).
set -u
OUT=$1 S=$(realpath "$2") W=$3 H=$4 SPP=$5 N=$6 fail=0; shift 6
for k in $(seq 1 $N); do
  for a in "$@"; do
    tag=${a%%=*}; IFS=: read -r bin dev g extra <<< "${a#*=}"
    d=$OUT/$tag; mkdir -p $d
    [ -f $d/s$k.exr ] && continue
    r=0; ( cd $d && CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02} ${WRAP:-} $bin $S -dw -r $W $H -s $SPP -v 2 \
        --set options.device $dev --set options.guiding $g --set options.seed $((k * 65536)) ${extra:-} -o s$k.exr > s$k.log 2>&1 ) \
      || { echo "FAIL $tag $k"; r=1; }
    w=$(grep -v 'double precision' $d/s$k.log | grep -i 'failed on\|illegal\|on the CPU\|warn' | head -2)
    [ -z "$w" ] || echo "WARN $tag $k: $w"
    [ $r = 1 ] || { grep -q 'render done in' $d/s$k.log &&
      ! grep -q 'failed on\|illegal\|on the CPU\|interrupted - writing partial render' $d/s$k.log; } || { echo "FALLBACK $tag $k"; r=1; }
    [ $r = 0 ] || { fail=1; [ ! -f $d/s$k.exr ] || mv $d/s$k.exr $d/s$k.exr.flagged; }
  done
done
exit $fail
