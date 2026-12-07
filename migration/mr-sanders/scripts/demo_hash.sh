#!/usr/bin/env bash
# demo_hash.sh BIN OUT [LIST]: the demo scenes LIST names (default the snapshot's demo_scenes.sha256; its hashes are
# checked first, from the checkout root) on one GPU (GPUS, default the 4070) at 320x240 8 spp, each in OUT/<scene>/;
# their pixel SHA-1s (iinfo --hash) into OUT/hashes.txt, which two runs compare by diff; exits 1 if a scene gave no
# image, its device failed or fell back to the CPU, or it was interrupted (line `<scene> <hash> fallback`; mr-sanders
# writes a partial image and exits 0). WRAP prefixes each render.
set -u
B=$(realpath "$1") O=$(realpath -m "$2")
L=${3:-$(cd "$(dirname "$0")" && pwd)/../demo_scenes.sha256}
sha256sum --quiet -c "$L" || exit 1
mkdir -p "$O"; : > "$O/hashes.txt"
for s in $(awk '{print $2}' "$L"); do
  n=$(basename $s .sand); s=$(realpath $s); mkdir -p "$O/$n"
  (cd "$O/$n" && rm -f out.exr && CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02} ${WRAP:-} nice -n 19 "$B" $s \
     -dw -dp -v 0 -r 320 240 -s 8 --set options.device gpu -o out.exr > log.txt 2>&1)
  h=$(iinfo --hash "$O/$n/out.exr" 2>/dev/null | sed -n 's/.*SHA-1: *//p')
  f=$(grep -q 'rendering on the CPU\|failed on\|illegal\|interrupted - writing partial render' "$O/$n/log.txt" && echo ' fallback')
  echo "$n ${h:-none}$f" | tee -a "$O/hashes.txt"
done
! grep -qE ' (none|fallback)$' "$O/hashes.txt"
