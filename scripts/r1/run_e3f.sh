#!/usr/bin/env bash
# E3f (Reviewer 1.4): feature-space SMOTE baseline on 10 repeated splits. Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore
OUT=results/r1/e3
mkdir -p "$OUT/logs"
for s in 0 1 2 3 4 5 6 7 8 9; do
  sid=$(printf "seed_%03d" "$s")
  res=$OUT/$sid/flat_smote.json
  [[ -f $res ]] && continue
  echo "$(date '+%H:%M') $sid flat_smote"
  python3 scripts/r1/flat_smote.py --seed "$s" --split_dir "data/repeated_splits/$sid" \
    --output "$res" > "$OUT/logs/${sid}_flat_smote.log" 2>&1
done
echo "$(date '+%H:%M') E3f done"
