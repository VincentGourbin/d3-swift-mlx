#!/usr/bin/env bash
# Mesure les profils de référence avec `d3 bench` (Release) : un processus par profil, refroidissement entre
# deux, pic du processus par /usr/bin/time -l. Résultats : .local-runs/bench/<profil>.{json,log}.
#
# Usage : D3_MODELS_DIR=~/Library/Caches/models Scripts/bench-references.sh [runs] [pause_s] [profils...]
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS="${1:-5}"; PAUSE="${2:-60}"; shift 2 2>/dev/null || shift $#
PROFILES=("$@")
[ ${#PROFILES[@]} -eq 0 ] && PROFILES=(16bit-fast 16bit-lean 8bit-fast 8bit-lean 4bit-fast 4bit-lean 16bit-fast-text)
BIN=.xcodebuild/Build/Products/Release/d3
[ -x "$BIN" ] || { echo "build first: Scripts/check-build.sh"; exit 1; }
mkdir -p .local-runs/bench
sysctl -n machdep.cpu.brand_string hw.memsize | paste -sd' ' - > .local-runs/bench/machine.txt
sw_vers -productVersion >> .local-runs/bench/machine.txt
first=1
for p in "${PROFILES[@]}"; do
  [ $first -eq 0 ] && sleep "$PAUSE"; first=0
  echo "== $p"
  /usr/bin/time -l "$BIN" bench --profile "$p" --runs "$RUNS" --output ".local-runs/bench/$p.json" \
    > ".local-runs/bench/$p.log" 2>&1
  grep "^BENCH" ".local-runs/bench/$p.log"
  grep "maximum resident set size\|peak memory footprint" ".local-runs/bench/$p.log" | awk '{printf "  %s %.2f GB\n", $2" "$3" "$4, $1/1e9}'
done
