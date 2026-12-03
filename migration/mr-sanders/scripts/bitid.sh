#!/usr/bin/env bash
# bitid.sh DEV OUT BIN_A BIN_B [extra args...]: bitid1.sh with each binary, into OUT/{a,b}/<scene>; then cmp.py a b.
# Exits 1 if a render failed or a file differs.
set -u
DEV=$1 OUT=$2 A=$3 B=$4 fail=0; shift 4
H=$(cd "$(dirname "$0")" && pwd)
$H/bitid1.sh $DEV $OUT/a $A "$@" || fail=1
$H/bitid1.sh $DEV $OUT/b $B "$@" || fail=1
python3 $H/cmp.py $OUT/a $OUT/b || fail=1
exit $fail
