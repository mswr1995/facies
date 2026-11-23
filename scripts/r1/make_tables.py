"""Generate every results table of the revised IEEE Access manuscript from results/r1 (no hand-typed numbers).

All metrics are recomputed from the stored test confusion matrices (TTA), so every table uses one definition.
Output: MusawerIeeeAccess_R1/tables_generated/<name>.tex (pasted inline into _results.tex) and a JSON with
every number (results/r1/summary/tables.json) for the number audit.

Sources
  final       E9, splits 020-029 (pre-registered confirmation)
  confusion   E9 final model, confusion matrices summed over the 10 splits
  patches     E8 + E3, splits 000-009, class-weighted loss, centroid vs whole-grain patches
  baselines   E3 (+E3h hier_wce, flat_smote), splits 000-009, centroid patches
  oversampling E4 + E5 'paper' (= K 15, 27 batches/epoch), splits 000-009
  curriculum  E5, splits 000-009
  thresholds  E2, splits 000-009 (hierarchical model of E3) and the original seed-42 model
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
DEV = [f'seed_{i:03d}' for i in range(10)]
FIN = [f'seed_{i:03d}' for i in range(20, 30)]
OUT = Path('MusawerIeeeAccess_R1/tables_generated')
NUM = {}


def test_cm(path):
    d = json.load(open(path))
    if 'best' in d:
        d = d['best']
    if 'test_with_tta' in d:
        t = d['test_with_tta']
    elif 'tta' in d.get('test', {}):
        t = d['test']['tta']
    else:
        t = d['test']['lr_smote']['tta']
    return np.array(t['confusion_matrix'])


def metrics(cm):
    cm = np.asarray(cm, float)
    rec = np.diag(cm) / cm.sum(1)
    prec = np.divide(np.diag(cm), cm.sum(0), out=np.zeros(4), where=cm.sum(0) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0)
    return dict(ba=rec.mean() * 100, oa=np.trace(cm) / cm.sum() * 100, f1=f1.mean() * 100,
                **{c: rec[i] * 100 for i, c in enumerate(CL)},
                pel_int=cm[0, 3], int_pel=cm[3, 0])


def runs(pattern, seeds):
    return [metrics(test_cm(pattern.format(s=s))) for s in seeds]


def col(rs, k):
    return np.array([r[k] for r in rs])


def ms(rs, k, sd=True):
    v = col(rs, k)
    return f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}' if sd else f'{v.mean():.1f}'


def pval(a, b, k='ba'):
    x, y = col(a, k), col(b, k)
    if np.allclose(x, y):
        return None, 0
    return float(wilcoxon(x, y).pvalue), int((x > y).sum())


def fp(p):
    if p is None:
        return '--'
    return f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


def save(name, tex, numbers):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.tex').write_text(tex)
    NUM[name] = numbers
    print(f'--- {name}\n{tex}')


def summary(rs):
    return {k: [float(col(rs, k).mean()), float(col(rs, k).std(ddof=1))] for k in rs[0]}


REC_HEAD = r'\textbf{Peloid} & \textbf{Ooid} & \textbf{Broken ooid} & \textbf{Intraclast}'

# ---------------------------------------------------------------- final (E9)
final = {
    'final': ('Hierarchical (final model)', 'Whole grain', 'Class-weighted BCE', 'results/r1/e9/{s}/new.json'),
    'flat_new': ('Flat', 'Whole grain', 'Class-weighted CE', 'results/r1/e9/{s}/flat_new.json'),
    'paper': ('Hierarchical', 'Centroid', 'Focal + 15$\\times$ oversampling + curriculum', 'results/r1/e9/{s}/paper.json'),
    'flat_paper': ('Flat', 'Centroid', 'Cross-entropy', 'results/r1/e9/{s}/flat_paper.json'),
}
R = {k: runs(v[3], FIN) for k, v in final.items()}
lines, nums = [], {}
for k, (arch, patch, loss, _) in final.items():
    p, w = pval(R['final'], R[k])
    lines.append(f'{arch} & {patch} & {loss} & {ms(R[k], "ba")} & {ms(R[k], "oa")} & {ms(R[k], "f1")} & '
                 + ' & '.join(ms(R[k], c) for c in CL) + f' & {fp(p)} \\\\')
    nums[k] = dict(summary(R[k]), p_vs_final=p, final_better_on=10 - w if p is not None else None)
tex = r'''\begin{table*}[t]
\centering
\caption{Test results on ten splits that were not used during model development (mean $\pm$ standard deviation over the splits; inference-time augmentation for all models). BA: balanced accuracy; OA: overall accuracy; per-class values are recall. $p$: paired Wilcoxon signed-rank test of BA against the final model.}
\label{tab:final}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllccccccccc}
\toprule
\textbf{Model} & \textbf{Patches} & \textbf{Loss and training} & \textbf{BA} & \textbf{OA} & \textbf{Macro-F1} & ''' + REC_HEAD + r''' & $\boldsymbol{p}$ \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}%
}
\end{table*}
'''
save('final', tex, nums)

# ---------------------------------------------------------------- pooled confusion matrix
cm = sum(test_cm(f'results/r1/e9/{s}/new.json') for s in FIN)
prec = np.diag(cm) / cm.sum(0) * 100
rows = '\n'.join(f'\\textbf{{{c}}} & ' + ' & '.join(f'{v:,}'.replace(',', '{,}') for v in cm[i]) + ' \\\\'
                 for i, c in enumerate(CL))
tex = r'''\begin{table}[t]
\centering
\caption{Confusion matrix of the final model, summed over the ten test sets of Table~\ref{tab:final}. Rows are true classes; columns are predicted classes. The last row gives the precision of each predicted class.}
\label{tab:confusion}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Actual $\backslash$ Predicted} & ''' + REC_HEAD + r''' \\
\midrule
''' + rows + r'''
\midrule
\textit{Precision (\%)} & ''' + ' & '.join(f'{v:.1f}' for v in prec) + r''' \\
\bottomrule
\end{tabular}
\end{table}
'''
save('confusion', tex, dict(cm=cm.tolist(), precision=prec.tolist()))

# ---------------------------------------------------------------- patches (E8 vs E3, dev splits)
pat = [('Flat', 'Centroid', 'results/r1/e3/{s}/flat_wce.json'),
       ('Flat', 'Whole grain', 'results/r1/e8/{s}/flat_wce_fitall.json'),
       ('Hierarchical', 'Centroid', 'results/r1/e3/{s}/hier_wce.json'),
       ('Hierarchical', 'Whole grain', 'results/r1/e8/{s}/hier_wce_fitall.json')]
P = [runs(f, DEV) for _, _, f in pat]
lines, nums = [], {}
for i, (arch, patch, _) in enumerate(pat):
    p, w = pval(P[i], P[i - 1]) if patch == 'Whole grain' else (None, 0)
    lines.append(f'{arch} & {patch} & {ms(P[i], "ba")} & {ms(P[i], "f1")} & '
                 + ' & '.join(ms(P[i], c) for c in CL) + f' & {col(P[i], "pel_int").mean():.1f} & {fp(p)} \\\\')
    nums[f'{arch} {patch}'] = dict(summary(P[i]), p_vs_centroid=p, better_on=w if p is not None else None)
tex = r'''\begin{table*}[t]
\centering
\caption{Centroid patches (fixed 96$\times$96 pixel window around the grain centre) and whole-grain patches (square around the whole grain, resized to 96$\times$96 pixels), both with the class-weighted loss. Mean $\pm$ standard deviation over the ten development splits. P$\to$I: peloids predicted as intraclasts per test set. $p$: paired Wilcoxon test of BA against the same model with centroid patches.}
\label{tab:patches}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
\textbf{Model} & \textbf{Patches} & \textbf{BA} & \textbf{Macro-F1} & ''' + REC_HEAD + r''' & \textbf{P$\to$I} & $\boldsymbol{p}$ \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}%
}
\end{table*}
'''
save('patches', tex, nums)

# ---------------------------------------------------------------- baselines (E3, dev splits)
base = [('Flat', 'Cross-entropy', 'results/r1/e3/{s}/flat_ce.json'),
        ('Flat', 'Class-weighted cross-entropy', 'results/r1/e3/{s}/flat_wce.json'),
        ('Flat', 'Focal loss', 'results/r1/e3/{s}/flat_focal.json'),
        ('Flat', 'Cross-entropy + oversampling', 'results/r1/e3/{s}/flat_ce_os.json'),
        ('Flat', 'Focal loss + oversampling', 'results/r1/e3/{s}/flat_focal_os.json'),
        ('Flat', 'SMOTE on features + logistic regression', 'results/r1/e3/{s}/flat_smote.json'),
        ('Hierarchical', 'Focal + 15$\\times$ oversampling + curriculum', 'results/r1/e3/{s}/hierarchical.json'),
        ('Hierarchical', 'Class-weighted BCE', 'results/r1/e3/{s}/hier_wce.json')]
B = [runs(f, DEV) for _, _, f in base]
ref = B[6]
lines, nums = [], {}
for i, (arch, loss, _) in enumerate(base):
    p, w = pval(B[i], ref)
    lines.append(f'{arch} & {loss} & {ms(B[i], "ba")} & {ms(B[i], "f1")} & '
                 + ' & '.join(ms(B[i], c) for c in CL) + f' & {fp(p)} \\\\')
    nums[f'{arch} {loss}'] = dict(summary(B[i]), p_vs_hier_paper=p, better_on=w if p is not None else None)
tex = r'''\begin{table*}[t]
\centering
\caption{Flat baselines and the hierarchical model with centroid patches. Mean $\pm$ standard deviation over the ten development splits. $p$: paired Wilcoxon test of BA against the hierarchical model trained with focal loss, oversampling and the curriculum.}
\label{tab:baselines}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
\textbf{Model} & \textbf{Loss and training} & \textbf{BA} & \textbf{Macro-F1} & ''' + REC_HEAD + r''' & $\boldsymbol{p}$ \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}%
}
\end{table*}
'''
save('baselines', tex, nums)


# ---------------------------------------------------------------- oversampling (E4, dev splits)
def e45(exp, name):
    return [json.load(open(f'results/r1/{exp}/{s}/{name}.json')) for s in DEV]


def gap(js):
    return np.mean([(j['best']['train']['no_tta']['balanced_accuracy'] - j['best']['val']['no_tta']['balanced_accuracy']) * 100
                    for j in js])


ctrl_js = e45('e5', 'paper')
ctrl = [metrics(np.array(j['best']['test']['tta']['confusion_matrix'])) for j in ctrl_js]
lines, nums = [], {}
for K in [1, 5, 10, 15, 20, 30]:
    nat_js = ctrl_js if K == 15 else e45('e4', f'os{K}')
    fix_js = ctrl_js if K == 15 else e45('e4', f'os{K}_fb27')
    nat = [metrics(np.array(j['best']['test']['tta']['confusion_matrix'])) for j in nat_js]
    fix = [metrics(np.array(j['best']['test']['tta']['confusion_matrix'])) for j in fix_js]
    p, w = pval(fix, ctrl)
    lines.append(f'{K} & {nat_js[0]["batches_per_epoch"]} & {ms(nat, "ba")} & {ms(fix, "ba")} & '
                 f'{ms(fix, "Broken ooid")} & {gap(fix_js):.1f} & {fp(p)} \\\\')
    nums[f'K{K}'] = dict(batches=nat_js[0]['batches_per_epoch'], natural=summary(nat), fixed=summary(fix),
                        gap_fixed=float(gap(fix_js)), p_fixed_vs_K15=p, better_on=w if p is not None else None)
tex = r'''\begin{table}[t]
\centering
\caption{Hierarchical model (focal loss, curriculum, centroid patches) with each broken ooid repeated $K$ times. Mean $\pm$ standard deviation over the ten development splits. The natural epoch length grows with $K$; the fixed length is 27 batches for every $K$. Gap: training minus validation BA. $p$: paired Wilcoxon test of BA (fixed length) against $K=15$.}
\label{tab:oversampling}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{cccccccc}
\toprule
$\boldsymbol{K}$ & \textbf{Batches} & \textbf{BA, natural} & \textbf{BA, fixed} & \textbf{Broken ooid} & \textbf{Gap} & $\boldsymbol{p}$ \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}%
}
\end{table}
'''
save('oversampling', tex, nums)

# ---------------------------------------------------------------- curriculum (E5, dev splits)
names = [('paper', 'Four phases (1--4)'), ('joint', 'Joint training, no phases'), ('noP1', 'Without phase 1'),
         ('noP2', 'Without phase 2'), ('noP3', 'Without phase 3'), ('noP4', 'Without phase 4')]
lines, nums = [], {}
for n, label in names:
    js = e45('e5', n)
    m = [metrics(np.array(j['best']['test']['tta']['confusion_matrix'])) for j in js]
    p, w = pval(m, ctrl)
    ph = [j['best_phase'] for j in js]
    phs = '--' if n == 'joint' else ', '.join(f'{q[1:]} ({ph.count(q)})' for q in sorted(set(ph)))
    lines.append(f'{label} & {ms(m, "ba")} & {ms(m, "Broken ooid")} & {f"{w}/10" if p is not None else "--"} & {fp(p)} & {phs} \\\\')
    nums[n] = dict(summary(m), p_vs_paper=p, better_on=w if p is not None else None, best_phases=ph)
tex = r'''\begin{table*}[t]
\centering
\caption{Training schedules for the hierarchical model (focal loss, 15$\times$ oversampling, centroid patches). Mean $\pm$ standard deviation over the ten development splits. Better on: number of splits on which the schedule reached a higher BA than the four-phase schedule; $p$: paired Wilcoxon test against the four-phase schedule. Best checkpoint: phase in which the checkpoint with the highest validation BA was found, with the number of splits in brackets.}
\label{tab:curriculum}
\begin{tabular}{lccccl}
\toprule
\textbf{Schedule} & \textbf{BA} & \textbf{Broken ooid} & \textbf{Better on} & $\boldsymbol{p}$ & \textbf{Best checkpoint} \\
\midrule
''' + '\n'.join(lines) + r'''
\bottomrule
\end{tabular}
\end{table*}
'''
save('curriculum', tex, nums)

# ---------------------------------------------------------------- thresholds (E2)
E = [json.load(open(f'results/r1/e2/{s}.json'))['tta'] for s in DEV]
lines = []
d0 = np.array([e['test_default']['balanced_accuracy'] for e in E]) * 100
d1 = np.array([e['test_selected']['balanced_accuracy'] for e in E]) * 100
for i, e in enumerate(E):
    t = e['selected_thresholds']
    lines.append(f'{i + 1} & {t[0]:.2f} & {t[1]:.2f} & {t[2]:.2f} & {d0[i]:.1f} & {d1[i]:.1f} \\\\')
p = float(wilcoxon(d1, d0).pvalue)
r42 = json.load(open('results/r1/e2/reference_seed42.json'))['tta']
tex = r'''\begin{table}[t]
\centering
\caption{Thresholds of the three heads selected on the validation set of each development split, and test BA with the fixed threshold of 0.5 and with the selected thresholds (hierarchical model with focal loss, oversampling and the curriculum). $t_1$, $t_2$, $t_3$: thresholds of Stages 1, 2 and 3.}
\label{tab:thresholds}
\begin{tabular}{cccccc}
\toprule
\textbf{Split} & $\boldsymbol{t_1}$ & $\boldsymbol{t_2}$ & $\boldsymbol{t_3}$ & \textbf{BA, 0.5} & \textbf{BA, tuned} \\
\midrule
''' + '\n'.join(lines) + r'''
\midrule
\multicolumn{4}{l}{Mean $\pm$ SD} & ''' + f'{d0.mean():.1f} $\\pm$ {d0.std(ddof=1):.1f} & {d1.mean():.1f} $\\pm$ {d1.std(ddof=1):.1f}' + r''' \\
\bottomrule
\end{tabular}
\end{table}
'''
save('thresholds', tex, dict(default=[float(d0.mean()), float(d0.std(ddof=1))], tuned=[float(d1.mean()), float(d1.std(ddof=1))],
                             p=p, better_on=int((d1 > d0).sum()), thresholds=[e['selected_thresholds'] for e in E],
                             seed42=dict(default=r42['test_default']['balanced_accuracy'] * 100,
                                         tuned=r42['test_selected']['balanced_accuracy'] * 100,
                                         thresholds=r42['selected_thresholds'])))

# ---------------------------------------------------------------- errors by image resolution (E9 final model)
import sys  # noqa: E402
sys.path.insert(0, 'scripts')
from generate_figures import SOURCE_PX_PER_UM  # noqa: E402
geo = {g['grain_id']: g for g in json.load(open('results/r1/final/grain_geometry.json'))}


def route(l):
    return np.where(l[:, 0] > 0, 0, np.where(l[:, 1] <= 0, 3, np.where(l[:, 2] > 0, 1, 2)))


D, M, Y, Pp = [], [], [], []
for s in FIN:
    z = np.load(f'results/r1/e9/{s}/new.test_logits.npz')
    for g in z['grain_ids']:
        gg = geo[int(g)]
        D.append(2 * np.sqrt(gg['area_px'] / SOURCE_PX_PER_UM[gg['image']] ** 2 / np.pi))
        M.append(round(SOURCE_PX_PER_UM[gg['image']], 2))
    Y += list(z['y']); Pp += list(route(z['logits_tta']))
D, M, Y, Pp = map(np.array, (D, M, Y, Pp))
pel = Y == 0
lines, nums = [], {}
groups = [(0.28, '0.28'), ((0.55, 0.58), '0.55--0.58'), (1.54, '1.54')]
for mv, lab in groups:
    gm = np.isin(M, mv)
    sel = pel & gm
    med = np.median(D[sel])
    small, large = sel & (D < med), sel & (D >= med)
    n_img = len({g['image'] for g in geo.values() if np.isin(round(SOURCE_PX_PER_UM[g['image']], 2), mv)})
    n_int = sum(1 for g in geo.values() if g['label'] == 'Intraclast' and np.isin(round(SOURCE_PX_PER_UM[g['image']], 2), mv))
    share_err = (sel & (Pp == 3)).sum() / (pel & (Pp == 3)).sum() * 100
    lines.append(f'{lab} & {n_img} & {n_int} & {sel.sum() / 10:.0f} & {np.mean(Pp[sel] == 3) * 100:.1f} & '
                 f'{np.mean(Pp[small] == 3) * 100:.1f} & {np.mean(Pp[large] == 3) * 100:.1f} & {share_err:.0f} \\\\')
    nums[lab] = dict(images=n_img, intraclasts_in_dataset=n_int, test_peloids_per_split=float(sel.sum() / 10),
                     p_to_i=float(np.mean(Pp[sel] == 3) * 100), small=float(np.mean(Pp[small] == 3) * 100),
                     large=float(np.mean(Pp[large] == 3) * 100), median_diam_um=float(med), share_of_errors=float(share_err))
nums['diameter_um_median'] = dict(correct_peloid=float(np.median(D[pel & (Pp == 0)])),
                                  peloid_as_intraclast=float(np.median(D[pel & (Pp == 3)])),
                                  intraclast=float(np.median(D[Y == 3])))
tex = r"""\begin{table}[t]
\centering
\caption{Peloids predicted as intraclasts by the final model, grouped by the resolution of the source micrograph (ten final splits pooled). Intraclasts: number of intraclasts in the whole dataset from these micrographs. Peloids: test peloids per split. P$\to$I: percentage of peloids predicted as intraclasts, for all peloids and for the smaller and larger half of the peloids in each group (split at the median equivalent diameter). Share: percentage of all peloid-to-intraclast errors.}
\label{tab:errors}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{px/$\mu$m} & \textbf{Images} & \textbf{Intraclasts} & \textbf{Peloids} & \textbf{P$\to$I} & \textbf{Smaller} & \textbf{Larger} & \textbf{Share} \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
save('errors', tex, nums)

Path('results/r1/summary').mkdir(parents=True, exist_ok=True)
json.dump(NUM, open('results/r1/summary/tables.json', 'w'), indent=1, default=float)
