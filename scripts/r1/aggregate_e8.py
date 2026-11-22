"""Aggregate E8 (whole-grain patches) against the old-patch E3 runs on the same 10 repeated splits.
Test metrics with TTA; paired Wilcoxon vs the old patches for the same model."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

SEEDS = [f'seed_{i:03d}' for i in range(10)]
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']


def load(path):
    return json.load(open(path)) if Path(path).exists() else None


def metrics(r):
    t = r['test']['tta']
    cm = np.array(t['confusion_matrix'])
    return dict(ba=t['balanced_accuracy'] * 100, f1=t['macro_f1'] * 100,
                **{c: t['per_class_recall'][c] * 100 for c in CL},
                pel_to_int=int(cm[0, 3]), int_to_pel=int(cm[3, 0]))


rows = {}
for model in ['flat_wce', 'hier_wce']:
    for p in ['old', 'fit96', 'fitall']:
        runs = [load(f'results/r1/e3/{s}/{model}.json' if p == 'old' else f'results/r1/e8/{s}/{model}_{p}.json')
                for s in SEEDS]
        if any(r is None for r in runs):
            print(f'{model} {p}: {sum(r is not None for r in runs)}/10 done'); continue
        rows[f'{model} {p}'] = [metrics(r) for r in runs]

print(f"{'run':16s} {'BA':>11s} {'diff':>5s} {'p':>6s} win {'F1':>5s}  Pel   Ooi   Bro   Int   P->I  I->P")
out = {}
for n, ms in rows.items():
    ba = np.array([m['ba'] for m in ms]); ref = rows.get(n.split()[0] + ' old')
    if ref is not None and not n.endswith('old'):
        r = np.array([m['ba'] for m in ref]); d = ba - r
        diff, p, win = d.mean(), wilcoxon(ba, r).pvalue, int((d > 0).sum())
    else:
        diff, p, win = 0.0, float('nan'), 0
    mean = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    print(f"{n:16s} {ba.mean():5.1f}±{ba.std(ddof=1):4.1f} {diff:+5.1f} {p:6.3f} {win:2d}  {mean['f1']:5.1f} "
          f"{mean['Peloid']:5.1f} {mean['Ooid']:5.1f} {mean['Broken ooid']:5.1f} {mean['Intraclast']:5.1f} "
          f"{mean['pel_to_int']:5.1f} {mean['int_to_pel']:5.1f}")
    out[n] = dict(mean=mean, ba_sd=float(ba.std(ddof=1)), diff_vs_old=float(diff), p=float(p), wins=win, per_split=ms)
Path('results/r1/summary').mkdir(parents=True, exist_ok=True)
json.dump(out, open('results/r1/summary/e8.json', 'w'), indent=1)
