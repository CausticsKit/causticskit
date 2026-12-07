#!/usr/bin/env bash
# pin.sh SRC [PIN]: PIN (default CSK_PIN, else ~/Documents/oc-work/oc-pin) must be a clean checkout of the full SHA that
# SRC's CMake files give FetchContent_Declare(causticskit ...) as GIT_TAG, or (opencaustics ...) in a commit from before
# mr-sanders took the library's new name. Prints that name and both SHAs; exits 2 if SRC pins neither, 1 on any mismatch.
set -euo pipefail
SRC=$1 PIN=${2:-${CSK_PIN:-$HOME/Documents/oc-work/oc-pin}}
blk=$(grep -hPzo '(?si)FetchContent_Declare\(\s*\K(causticskit|opencaustics)\b[^)]*' "$SRC"/CMakeLists.txt \
      "$SRC"/cmake/*.cmake | tr '\0' '\n') || { echo "pin.sh: $SRC pins no CausticsKit" >&2; exit 2; }
tag=$(grep -Po 'GIT_TAG\s+\K[0-9a-f]{40}\b' <<< "$blk") ||
  { echo "pin.sh: $SRC's CausticsKit GIT_TAG is not a full SHA" >&2; exit 1; }
head=$(git -C "$PIN" rev-parse HEAD)
dirty=$(git -C "$PIN" status --porcelain)
echo "pin: $SRC ${blk%%[[:space:]]*} GIT_TAG $tag, $PIN at $head${dirty:+ with changes}"
[ "$head" = "$tag" ] && [ -z "$dirty" ] || { echo "pin.sh: $PIN is not the clean pinned SHA" >&2; exit 1; }
