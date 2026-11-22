#!/usr/bin/env bash
# E9: pre-registered confirmation on untouched splits seed_020..029 (see results/r1/e9/PREREGISTRATION.md). Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore
OUT=results/r1/e9
mkdir -p "$OUT/logs"
for s in 20 21 22 23 24 25 26 27 28 29; do
  sid=$(printf "seed_%03d" "$s"); sd=data/repeated_splits/$sid; ck=checkpoints/r1/tmp/e9_$sid
  go() { local name=$1; shift; local res=$OUT/$sid/$name.json
    [[ -f $res ]] && return 0
    echo "$(date '+%H:%M') $sid $name"
    python3 "$@" --seed "$s" --split_dir "$sd" --checkpoint_dir "${ck}_$name" --output "$res" \
      > "$OUT/logs/${sid}_$name.log" 2>&1; }
  go new        scripts/r1/hier_weighted.py --patches_dir data/processed/patches_fitall
  go flat_new   scripts/r1/flat_variants.py --variant wce --patches_dir data/processed/patches_fitall
  go paper      scripts/r1/hier_train.py --schedule paper
  go flat_paper scripts/r1/flat_variants.py --variant ce
done
echo "$(date '+%H:%M') E9 done"
