#!/usr/bin/env bash
# E3h: hierarchical architecture trained with the flat weighted-CE recipe, 10 repeated splits. Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore
OUT=results/r1/e3
mkdir -p "$OUT/logs"
for s in 0 1 2 3 4 5 6 7 8 9; do
  sid=$(printf "seed_%03d" "$s")
  res=$OUT/$sid/hier_wce.json
  [[ -f $res ]] && continue
  echo "$(date '+%H:%M') $sid hier_wce"
  python3 scripts/r1/hier_weighted.py --seed "$s" --split_dir "data/repeated_splits/$sid" \
    --checkpoint_dir "checkpoints/r1/e3/$sid/hier_wce" --output "$res" \
    > "$OUT/logs/${sid}_hier_wce.log" 2>&1
done
echo "$(date '+%H:%M') E3h done"
