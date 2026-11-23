"""Aggregate E9 pre-registered confirmation (seeds 020-029). See results/r1/e9/PREREGISTRATION.md.
H1: NEW > PAPER (primary, paired Wilcoxon two-sided, alpha 0.05). H2: NEW vs FLAT-NEW. H3: NEW vs FLAT-PAPER."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

SEEDS = [f'seed_{i:03d}' for i in range(20, 30)]
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
MODELS = ['new', 'flat_new', 'paper', 'flat_paper']


def metrics(r):
    t = (r['best'] if 'best' in r else r)['test']['tta']
    cm = np.array(t['confusion_matrix'])
    return dict(ba=t['balanced_accuracy'] * 100, f1=t['macro_f1'] * 100,
                **{c: t['per_class_recall'][c] * 100 for c in CL},
                pel_to_int=int(cm[0, 3]), int_to_pel=int(cm[3, 0]))


rows = {}
for m in MODELS:
    runs = [Path(f'results/r1/e9/{s}/{m}.json') for s in SEEDS]
    done = [json.load(open(p)) for p in runs if p.exists()]
    if len(done) < 10:
        print(f'{m}: {len(done)}/10 done')
        continue
    rows[m] = [metrics(r) for r in done]

print(f"{'model':11s} {'BA':>11s} {'F1':>11s}   Pel   Ooi   Bro±SD      Int   P->I  I->P")
out = {'models': {}, 'tests': {}}
for m, ms in rows.items():
    a = lambda k: np.array([x[k] for x in ms])
    print(f"{m:11s} {a('ba').mean():5.1f}±{a('ba').std(ddof=1):4.1f} {a('f1').mean():5.1f}±{a('f1').std(ddof=1):4.1f} "
          f"{a('Peloid').mean():5.1f} {a('Ooid').mean():5.1f} {a('Broken ooid').mean():5.1f}±{a('Broken ooid').std(ddof=1):4.1f} "
          f"{a('Intraclast').mean():5.1f} {a('pel_to_int').mean():5.1f} {a('int_to_pel').mean():5.1f}")
    out['models'][m] = dict(mean={k: float(a(k).mean()) for k in ms[0]},
                            sd={k: float(a(k).std(ddof=1)) for k in ms[0]}, per_split=ms)

for name, (x, y) in {'H1 new vs paper': ('new', 'paper'), 'H2 new vs flat_new': ('new', 'flat_new'),
                     'H3 new vs flat_paper': ('new', 'flat_paper')}.items():
    if x in rows and y in rows:
        for k in ['ba', 'f1']:
            bx, by = np.array([r[k] for r in rows[x]]), np.array([r[k] for r in rows[y]])
            d = bx - by
            p = float(wilcoxon(bx, by).pvalue)
            print(f'{name:22s} {k}: diff {d.mean():+5.1f}  wins {int((d > 0).sum())}/10  p={p:.4f}')
            out['tests'][f'{name} {k}'] = dict(diff=float(d.mean()), wins=int((d > 0).sum()), p=p)

Path('results/r1/summary').mkdir(parents=True, exist_ok=True)
json.dump(out, open('results/r1/summary/e9.json', 'w'), indent=1)
