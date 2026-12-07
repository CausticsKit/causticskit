#!/bin/bash
# build.sh BUILD [JOBS]: every OptiX module first, if any (their edges do not propagate), then TARGETS (default the renderer;
# empty: the modules alone). A build whose CausticsKit comes from a source dir runs pin.sh on it first. Once the
# renderer is built, BUILD/source.tree names the git tree it was built from (tracked edits included), for modules.sh --ir.
set -e
D=$1; J=${2:-12}
S=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$D/CMakeCache.txt")
P=$(sed -n 's/^FETCHCONTENT_SOURCE_DIR_\(CAUSTICSKIT\|OPENCAUSTICS\):[A-Z]*=\(.\)/\2/p' "$D/CMakeCache.txt" | sort -u)
[ -z "$P" ] || "$(dirname "$0")/pin.sh" "$S" "$P"
rm -f "$D/source.tree"
W=$(git -C "$S" stash create 2>/dev/null) && R=$(git -C "$S" rev-parse "${W:-HEAD}^{tree}" 2>/dev/null) || R=
ulimit -v 8000000
T=$(cmake --build $D --target help | grep -o 'sanders_optix_[a-z_]*' | sort -u | tr '\n' ' ')
[ -z "$T" ] || cmake --build $D --target $T -j$J
T=${TARGETS-sanders-render}
[ -z "$T" ] || cmake --build $D --target $T -j$J
case " $T " in *" sanders-render "*) if [ -n "$R" ]; then echo "$R" > "$D/source.tree"
  else echo "build.sh: $S's git tree unknown (git stash create failed), no source.tree" >&2; fi;; esac
