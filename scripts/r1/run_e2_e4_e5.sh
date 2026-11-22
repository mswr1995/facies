#!/usr/bin/env bash
# Queue: E2 on the 10 E3 hierarchical checkpoints, then E5 (curriculum) and E4 (oversampling factor)
# on the 10 repeated splits. Resumable: finished result files are skipped.
#   results/r1/e2/seed_XXX.json
#   results/r1/e5/seed_XXX/{paper,joint,noP1,noP2,noP3,noP4}.json   (paper = 15x control, shared with E4)
#   results/r1/e4/seed_XXX/os{K}.json        natural epoch length
#   results/r1/e4/seed_XXX/os{K}_fb27.json   fixed 27 batches/epoch (= epoch length at 15x)
set -euo pipefail
cd "$(dirname "$0")/../.."
export TQDM_DISABLE=1 PYTHONWARNINGS=ignore
SEEDS="0 1 2 3 4 5 6 7 8 9"
mkdir -p results/r1/e2 results/r1/e4/logs results/r1/e5/logs

for s in $SEEDS; do
  sid=$(printf "seed_%03d" "$s"); res=results/r1/e2/$sid.json
  [[ -f $res ]] && continue
  echo "$(date '+%H:%M') E2 $sid"
  python3 scripts/r1/thresholds.py --checkpoint "checkpoints/r1/e3/$sid/hierarchical/best_model.pth" \
    --split_dir "data/repeated_splits/$sid" --output "$res" > "results/r1/e2/$sid.log" 2>&1
done

run() {  # exp sid name args...
  local exp=$1 sid=$2 name=$3; shift 3
  local res=results/r1/$exp/$sid/$name.json
  [[ -f $res ]] && return 0
  echo "$(date '+%H:%M') $exp $sid $name"
  python3 scripts/r1/hier_train.py --seed "${sid#seed_}" --split_dir "data/repeated_splits/$sid" \
    --checkpoint_dir "checkpoints/r1/tmp/${exp}_${sid}_${name}" --output "$res" "$@" \
    > "results/r1/$exp/logs/${sid}_$name.log" 2>&1
}

for s in $SEEDS; do sid=$(printf "seed_%03d" "$s")
  for sch in paper joint noP1 noP2 noP3 noP4; do run e5 "$sid" "$sch" --schedule "$sch"; done
done
for s in $SEEDS; do sid=$(printf "seed_%03d" "$s")
  for k in 1 5 10 20 30; do run e4 "$sid" "os$k" --oversample "$k"; done
done
for s in $SEEDS; do sid=$(printf "seed_%03d" "$s")
  for k in 1 5 10 20 30; do run e4 "$sid" "os${k}_fb27" --oversample "$k" --fixed_batches 27; done
done
echo "$(date '+%H:%M') queue done"
