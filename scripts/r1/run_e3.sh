#!/usr/bin/env bash
# E3 (Reviewer 1.4): flat imbalance-aware baselines + hierarchical reference on 10 repeated splits.
# Resumable: runs whose result JSON exists are skipped. Logs: results/r1/e3/logs/.
# Training seed = split index, so every model sees the same split and seed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore

OUT=results/r1/e3
CKPT=checkpoints/r1/e3
mkdir -p "$OUT/logs"
FLAT_VARIANTS=(ce wce focal ce_os focal_os)

for s in 0 1 2 3 4 5 6 7 8 9; do
  sid=$(printf "seed_%03d" "$s")
  split=data/repeated_splits/$sid

  res=$OUT/$sid/hierarchical.json
  if [[ ! -f $res ]]; then
    echo "$(date '+%H:%M') $sid hierarchical"
    python3 scripts/exp_combined.py --seed "$s" --split_dir "$split" \
      --checkpoint_dir "$CKPT/$sid/hierarchical" --output "$res" \
      > "$OUT/logs/${sid}_hierarchical.log" 2>&1
  fi

  for v in "${FLAT_VARIANTS[@]}"; do
    res=$OUT/$sid/flat_$v.json
    [[ -f $res ]] && continue
    echo "$(date '+%H:%M') $sid flat_$v"
    python3 scripts/r1/flat_variants.py --variant "$v" --seed "$s" --split_dir "$split" \
      --checkpoint_dir "$CKPT/$sid/flat_$v" --output "$res" \
      > "$OUT/logs/${sid}_flat_$v.log" 2>&1
  done
done
echo "$(date '+%H:%M') E3 done"
