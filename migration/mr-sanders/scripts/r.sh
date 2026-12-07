#!/usr/bin/env bash
# r.sh BIN DEV SCENE OUT [args...]: one render into OUT/ (cwd there: AOVs land in it), out.exr + log, the scene's
# sha256; OUT's old EXRs are removed first. Fails, deleting the render's EXRs, if the render failed, was interrupted
# (mr-sanders writes the partial image and exits 0) or never logged "render done in" (it runs at -v 3), or, on gpu or
# xpu, a device failed or fell back to the CPU (mr-sanders' "<what> failed on <gpu>", "rendering on the CPU").
# GPU = GPUS (default the 4070) with one host thread; CPU at CPUJ (default 4) threads unless args give -j;
# WRAP prefixes the render (e.g. a lock).
B=$(realpath "$1"); DEV=$2; S=$(realpath "$3"); O=$4; shift 4
mkdir -p "$O" && cd "$O" || exit 1
export CUDA_VISIBLE_DEVICES=${GPUS:-GPU-2e0de4ec-b35a-0ecd-7a1a-265091d67c02}
J=${CPUJ:-4}; [ "$DEV" = gpu ] && J=1
case " $* " in *" -j "*) J="";; esac
rm -f -- *.exr && sha256sum "$S" > scene.sha256 && ${WRAP:-} nice -n 19 "$B" "$S" -dw --set options.device "$DEV" ${J:+-j $J} -o out.exr -v 3 "$@" > log.txt 2>&1
rc=$?
bad=$(grep -c 'failed on\|illegal' log.txt) fb=$(grep -c 'rendering on the CPU' log.txt)
part=$(grep -c 'interrupted - writing partial render' log.txt); grep -q 'render done in' log.txt || part=$((part + 1))
echo "$O rc=$rc $(grep -o 'render done in [0-9.]*' log.txt | tail -1) bad=$bad fallback=$fb partial=$part"
[ $rc = 0 ] && [ $part = 0 ] && { [ "$DEV" = cpu ] || [ $((bad + fb)) = 0 ]; } && exit 0
rm -f -- *.exr; exit 1
