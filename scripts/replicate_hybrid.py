"""Confirmatory test of the hybrid gate result on the replication splits.

Runs the single pre-specified comparison from
results/hybrid_gate/PREREGISTRATION.md:

    D2_hiergate_tta_flatsub_tta  vs  B2_hier_tta
    two-sided paired Wilcoxon over the 10 replication splits, alpha = 0.05

Everything else it prints is exploratory and is labelled as such.

Prerequisites — training on seeds 010-019, then:

    python scripts/hybrid_gate_experiment.py --seed_start 10 --num_seeds 10 \
        --cache results/hybrid_gate/raw_scores_rep.json \
        --output results/hybrid_gate/summary_rep.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

PRIMARY = ('D2_hiergate_tta_flatsub_tta', 'B2_hier_tta')
SECONDARY = [('D2_hiergate_tta_flatsub_tta', 'A2_flat_tta'),
             ('D2_hiergate_tta_flatsub_tta', 'A_flat')]
CLASSES = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']


def paired(a, b):
    d = a - b
    return {'delta': float(d.mean() * 100), 'wins': int((d > 0).sum()),
            'n': len(d), 'p': float(stats.wilcoxon(a, b).pvalue)}


def main(args):
    rep = json.load(open(args.rep))
    disc = json.load(open(args.discovery)) if Path(args.discovery).exists() else None
    ba = {k: np.array(v['ba_per_seed']) for k, v in rep.items()}

    print('Replication set, seeds 010-019 — test balanced accuracy\n')
    print(f'{"config":32s} {"replication":>16s} {"discovery":>16s}')
    for k in sorted(ba):
        d = (f"{disc[k]['ba_mean']*100:7.2f}±{disc[k]['ba_std']*100:5.2f}"
             if disc and k in disc else ' ' * 13)
        print(f'{k:32s} {rep[k]["ba_mean"]*100:7.2f}±'
              f'{rep[k]["ba_std"]*100:5.2f} {d:>16s}')

    a, b = PRIMARY
    r = paired(ba[a], ba[b])
    verdict = 'CONFIRMED' if (r['p'] < args.alpha and r['delta'] > 0) else \
              ('REVERSED' if r['p'] < args.alpha else 'NOT CONFIRMED')

    print('\n' + '=' * 68)
    print('PRIMARY CONFIRMATORY TEST (pre-specified)')
    print('=' * 68)
    print(f'  {a}\n  vs {b}')
    print(f'  delta {r["delta"]:+.2f} pp, wins {r["wins"]}/{r["n"]}, '
          f'p = {r["p"]:.4f}, alpha = {args.alpha}')
    if disc:
        dd = paired(np.array(disc[a]['ba_per_seed']),
                    np.array(disc[b]['ba_per_seed']))
        print(f'  discovery set estimate was {dd["delta"]:+.2f} pp, '
              f'{dd["wins"]}/{dd["n"]}, p = {dd["p"]:.4f}')
    print(f'\n  VERDICT: {verdict}')

    print('\nSecondary, exploratory, uncorrected:')
    for x, y in SECONDARY:
        if x in ba and y in ba:
            s = paired(ba[x], ba[y])
            print(f'  {x} vs {y:26s} {s["delta"]:+6.2f} pp  '
                  f'wins {s["wins"]}/{s["n"]}  p = {s["p"]:.4f}')

    print('\nPer-class recall, replication set:')
    print(f'  {"config":32s} ' + ' '.join(f'{c[:6]:>8s}' for c in CLASSES))
    for k in (a, b, 'A2_flat_tta'):
        if k in rep:
            print(f'  {k:32s} ' +
                  ' '.join(f'{v*100:8.1f}' for v in rep[k]['recall_mean']))

    out = {'primary': {'config': a, 'baseline': b, **r, 'verdict': verdict,
                       'alpha': args.alpha},
           'replication_ba_mean': {k: rep[k]['ba_mean'] for k in rep}}
    json.dump(out, open(args.output, 'w'), indent=2)
    print(f'\nSaved to {args.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--rep', default='results/hybrid_gate/summary_rep.json')
    p.add_argument('--discovery', default='results/hybrid_gate/summary.json')
    p.add_argument('--output', default='results/hybrid_gate/replication.json')
    p.add_argument('--alpha', type=float, default=0.05)
    main(p.parse_args())
