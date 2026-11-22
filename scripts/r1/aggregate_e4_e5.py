"""Aggregate E5 (curriculum ablation, R1.7) and E4 (oversampling factor, R1.5) over the 10 repeated splits.
Control for both = E5 'paper' (15x, 27 batches/epoch). Paired Wilcoxon vs control on test BA (TTA)."""
import glob, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

SEEDS = [f'seed_{i:03d}' for i in range(10)]
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']


def load(exp, name):
    out = []
    for s in SEEDS:
        f = Path(f'results/r1/{exp}/{s}/{name}.json')
        out.append(json.load(open(f)) if f.exists() else None)
    return out


def stats(runs, ctrl):
    def ba(r, w): return r[w]['test']['tta']['balanced_accuracy'] * 100
    b = np.array([ba(r, 'best') for r in runs]); f = np.array([ba(r, 'final') for r in runs])
    c = np.array([ba(r, 'best') for r in ctrl])
    rec = {k: np.mean([r['best']['test']['tta']['per_class_recall'][k] * 100 for r in runs]) for k in CL}
    rsd = np.std([r['best']['test']['tta']['per_class_recall']['Broken ooid'] * 100 for r in runs], ddof=1)
    gap = np.mean([(r['best']['train']['no_tta']['balanced_accuracy'] - r['best']['val']['no_tta']['balanced_accuracy']) * 100 for r in runs])
    d = b - c
    p = wilcoxon(b, c).pvalue if np.any(d != 0) else float('nan')
    return dict(best=b.mean(), best_sd=b.std(ddof=1), final=f.mean(), final_sd=f.std(ddof=1),
                diff=d.mean(), p=p, wins=int((d > 0).sum()), recall=rec, broken_sd=rsd, train_val_gap=gap,
                phases=[r['best_phase'] for r in runs], batches=runs[0]['batches_per_epoch'])


ctrl = load('e5', 'paper')
rows = {}
for n in ['paper', 'joint', 'noP1', 'noP2', 'noP3', 'noP4']:
    rows[f'E5 {n}'] = stats(load('e5', n), ctrl)
for fb in ['', '_fb27']:
    for k in [1, 5, 10, 20, 30]:
        rows[f'E4 os{k}{fb}'] = stats(load('e4', f'os{k}{fb}'), ctrl)
    rows[f'E4 os15{fb} (=paper)'] = rows['E5 paper']

print(f"{'run':22s} {'bat':>3s} {'BA best':>12s} {'final':>11s} {'diff':>5s} {'p':>6s} win  Pel  Ooi  Bro(sd)     Int  gap  best phases")
for n, r in rows.items():
    rc = r['recall']
    print(f"{n:22s} {r['batches']:3d} {r['best']:5.1f}±{r['best_sd']:4.1f} {r['final']:5.1f}±{r['final_sd']:4.1f} "
          f"{r['diff']:+5.1f} {r['p']:6.3f} {r['wins']:2d}  {rc['Peloid']:4.1f} {rc['Ooid']:4.1f} "
          f"{rc['Broken ooid']:4.1f}({r['broken_sd']:4.1f}) {rc['Intraclast']:4.1f} {r['train_val_gap']:4.1f}  "
          f"{''.join(p[-1] for p in r['phases'])}")
Path('results/r1/summary').mkdir(parents=True, exist_ok=True)
json.dump(rows, open('results/r1/summary/e4_e5.json', 'w'), indent=1, default=float)
