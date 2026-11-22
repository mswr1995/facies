#!/usr/bin/env bash
# E8: whole-grain patches (fit96, fitall) with the simple recipe, 10 repeated splits. Resumable.
# Old-patch controls = results/r1/e3/seed_XXX/{flat_wce,hier_wce}.json.
# Order: flat_wce first (main answer early), then hier_wce.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore
OUT=results/r1/e8
mkdir -p "$OUT/logs"
run() {  # model patches seed
  local model=$1 p=$2 s=$3 sid; sid=$(printf "seed_%03d" "$3")
  local res=$OUT/$sid/${model}_$p.json
  [[ -f $res ]] && return 0
  echo "$(date '+%H:%M') $sid $model $p"
  if [[ $model == flat_wce ]]; then
    python3 scripts/r1/flat_variants.py --variant wce --seed "$s" --split_dir "data/repeated_splits/$sid" \
      --patches_dir "data/processed/patches_$p" --checkpoint_dir "checkpoints/r1/tmp/e8_${sid}_${model}_$p" \
      --output "$res" > "$OUT/logs/${sid}_${model}_$p.log" 2>&1
  else
    python3 scripts/r1/hier_weighted.py --seed "$s" --split_dir "data/repeated_splits/$sid" \
      --patches_dir "data/processed/patches_$p" --checkpoint_dir "checkpoints/r1/tmp/e8_${sid}_${model}_$p" \
      --output "$res" > "$OUT/logs/${sid}_${model}_$p.log" 2>&1
  fi
}
for m in flat_wce hier_wce; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    for p in fit96 fitall; do run "$m" "$p" "$s"; done
  done
done
echo "$(date '+%H:%M') E8 done"
