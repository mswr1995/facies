"""Choose the gate x subtree configuration on validation, then report test.

The hybrid study scored every configuration on the test split and reported the
best one. That is selection on test. This script redoes it properly:

  global   one configuration is chosen by mean validation BA over the 10 seeds,
           then its test BA is reported. Matches how a paper states a method.
  per-seed configuration is chosen independently on each seed's own validation
           split, then evaluated on that seed's test split. Fully nested, no
           test information enters the choice at any point.

Oracle configurations are excluded from the candidate pool: they read the true
label, so they are diagnostics, not candidates.

Needs both score dumps:
  python scripts/hybrid_gate_experiment.py --split val \
      --cache results/hybrid_gate/raw_scores_val.json \
      --output results/hybrid_gate/summary_val.json
  python scripts/hybrid_gate_experiment.py            # test, the default
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ORACLE_PREFIXES = ('E_', 'E2_')


def load(path):
    s = json.load(open(path))
    return {k: np.array(v['ba_per_seed']) for k, v in s.items()}, s


def main(args):
    val, val_raw = load(args.val)
    test, test_raw = load(args.test)

    candidates = sorted(k for k in val
                        if not k.startswith(ORACLE_PREFIXES) and k in test)
    n_seeds = len(next(iter(val.values())))

    print(f'{"config":32s} {"val BA":>14s} {"test BA":>14s}')
    print('-' * 62)
    for k in candidates:
        print(f'{k:32s} {val[k].mean()*100:7.2f}±{val[k].std()*100:5.2f} '
              f'{test[k].mean()*100:7.2f}±{test[k].std()*100:5.2f}')

    # ---------------------------------------------------- global selection
    winner = max(candidates, key=lambda k: val[k].mean())
    print(f'\nGlobal selection (mean val BA over {n_seeds} seeds)')
    print(f'  chosen on val : {winner}  ({val[winner].mean()*100:.2f})')
    print(f'  test BA       : {test[winner].mean()*100:.2f} '
          f'± {test[winner].std()*100:.2f}')

    for ref in args.compare:
        if ref not in test or ref == winner:
            continue
        d = test[winner] - test[ref]
        w = stats.wilcoxon(test[winner], test[ref])
        print(f'  vs {ref:28s} {d.mean()*100:+6.2f} pp  '
              f'wins {(d > 0).sum()}/{n_seeds}  p={w.pvalue:.4f}')

    # -------------------------------------------------- per-seed selection
    picks, scores = [], []
    for i in range(n_seeds):
        k = max(candidates, key=lambda c: val[c][i])
        picks.append(k)
        scores.append(test[k][i])
    scores = np.array(scores)

    print(f'\nPer-seed selection (config re-chosen on each seed\'s own val)')
    print(f'  test BA       : {scores.mean()*100:.2f} ± {scores.std()*100:.2f}')
    counts = {k: picks.count(k) for k in sorted(set(picks))}
    print('  picked        : ' + ', '.join(f'{k} x{v}' for k, v in counts.items()))
    for i, (k, sc) in enumerate(zip(picks, scores)):
        print(f'    seed {i}: {k:30s} val {val[k][i]*100:6.2f}  '
              f'test {sc*100:6.2f}')

    for ref in args.compare:
        if ref not in test:
            continue
        d = scores - test[ref]
        w = stats.wilcoxon(scores, test[ref])
        print(f'  vs {ref:28s} {d.mean()*100:+6.2f} pp  '
              f'wins {(d > 0).sum()}/{n_seeds}  p={w.pvalue:.4f}')

    out = {
        'candidates': candidates,
        'val_ba_mean': {k: float(val[k].mean()) for k in candidates},
        'test_ba_mean': {k: float(test[k].mean()) for k in candidates},
        'global': {
            'chosen': winner,
            'val_ba_mean': float(val[winner].mean()),
            'test_ba_mean': float(test[winner].mean()),
            'test_ba_std': float(test[winner].std()),
        },
        'per_seed': {
            'picks': picks,
            'test_ba_per_seed': scores.tolist(),
            'test_ba_mean': float(scores.mean()),
            'test_ba_std': float(scores.std()),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, 'w'), indent=2)
    print(f'\nSaved to {args.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--val', default='results/hybrid_gate/summary_val.json')
    p.add_argument('--test', default='results/hybrid_gate/summary.json')
    p.add_argument('--output', default='results/hybrid_gate/selection.json')
    p.add_argument('--compare', nargs='*',
                   default=['A_flat', 'A2_flat_tta', 'B2_hier_tta'])
    main(p.parse_args())
