#!/usr/bin/env bash
# gc.sh NAME [STEPS]: G-C steps 2-5 on the CPU for OW/build-m2 into OW/out/NAME (t0 against build-base, bitid1 and
# extras against base-out, the device modules against REF/modules; from W4, NOLOC=1, which adds step ir: modules.sh
# --ir of HEAD against REF/ir, refused unless HEAD is committed and is what build.sh last built into the candidate's
# build), in the checkout this script is in. BIN, BASEBIN, BO and REF replace the candidate, the base, base-out and the
# base's module references (default OW/out/5dd3702). Every render holds HEAVY's lock alone; OW/base-out/tools/tw logs
# its wall time. Ends with one line per step and exits 1 if any failed.
set -u
OW=${OW:-$HOME/Documents/oc-work}; BO=${BO:-$OW/base-out} O=$OW/out/$1 STEPS=${2:-t0 bitid extras modules$([ "${NOLOC:-0}" = 1 ] && echo ' ir')}
B=${BIN:-$OW/build-m2/apps/sanders-render} BASE=${BASEBIN:-$OW/build-base/apps/sanders-render} REF=${REF:-$OW/out/5dd3702}
HV=${HEAVY:-} TW=$OW/base-out/tools/tw VH=$OW/verify-home L=$O/logs
mkdir -p $L; cd "$(dirname "$0")/.."
export OW WRAP="$HV $TW"
fail=0 sum=""
res() { sum+="$1 rc=$2${3:+ $3}"$'\n'; [ "$2" = 0 ] || fail=1; }
scripts/pin.sh $PWD > $L/pin.txt 2>&1; res pin $? "$(head -1 $L/pin.txt)"
for s in $STEPS; do case $s in
t0) r=0; : > $L/t0.log; for t in pav city teapot mtlx openpbr hair hairbsdf sss vdb volemit fog atmo nested caustic gsplat gsrelight \
                 mbcam mbobj subdiv instance adaptive aovs; do
      HOME=$VH TLOG=$L/t0.times $HV $TW python3 scripts/verify.py t0 --bin $B --vs $BASE --scenes $t >> $L/t0.log 2>&1 || r=1
    done; res t0 $r "$(grep -c ' OK ' $L/t0.log)/22 OK";;
bitid) TLOG=$L/bitid1_cpu.times scripts/bitid1.sh cpu $O/cpu $B > $L/bitid1_cpu.log 2>&1; res bitid1 $?
    python3 scripts/cmp.py $BO/cpu $O/cpu > $L/cmp_cpu.txt 2>&1; res cmp_cpu $? "$(tail -1 $L/cmp_cpu.txt)";;
extras) TLOG=$L/extras_cpu.times scripts/extras.sh cpu $O/extras-cpu $B > $L/extras_cpu.log 2>&1; res extras $?
    python3 scripts/cmp.py $BO/extras/cpu $O/extras-cpu > $L/cmp_extras_cpu.txt 2>&1
    res cmp_extras $? "$(tail -1 $L/cmp_extras_cpu.txt)";;
modules) scripts/modules.sh ${B%/apps/sanders-render} $O/modules $REF/modules > $L/modules.txt 2>&1
    res modules $? "$(tail -1 $L/modules.txt)";;
ir) BUILD=${B%/apps/sanders-render} scripts/modules.sh --ir HEAD $O/ir $REF/ir > $L/ir.txt 2>&1; res ir $? "$(tail -1 $L/ir.txt)";;
esac; done
printf '%s' "$sum" | tee $L/summary.txt
exit $fail
