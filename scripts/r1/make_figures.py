"""Figures of the revised IEEE Access manuscript (final model, whole-grain patches).

  1c_wholegrain.png        Fig. 1(c): one whole-grain patch per class (same grains as the submitted Fig. 1c)
  fig2_patches_wholegrain.png   Fig. 2: 3 whole-grain patches per class (same random rule as the submitted Fig. 2)
  fig_patch_comparison.png  centroid patch vs whole-grain patch for three large grains
  fig4_pr_final.pdf         PR curves of the final model, pooled over the 10 final splits (E9, TTA logits)
  fig6_misclass_final.png   peloid->intraclast and intraclast->peloid errors of the final model (E9)

Scale bars: 50 um, drawn per patch from the micrograph resolution (px/um) and the resize factor of that patch.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_figures import SOURCE_PX_PER_UM  # noqa: E402

OUT = Path('MusawerIeeeAccess_R1/figs')
CL = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
COL = {'Peloid': '#4C72B0', 'Ooid': '#DD8452', 'Broken ooid': '#55A868', 'Intraclast': '#C44E52'}
OLD = Path('data/processed/patches')
NEW = Path('data/processed/patches_fitall')
META = json.load(open('data/processed/grain_metadata.json'))
SCALE = {g['grain_id']: g['scale'] for g in json.load(open(NEW / 'crop_info.json'))['grains']}
GEO = {g['grain_id']: g for g in json.load(open('results/r1/final/grain_geometry.json'))}
FIN = [f'seed_{i:03d}' for i in range(20, 30)]


def load(d, gid):
    return cv2.cvtColor(cv2.imread(str(d / META[gid]['patch_filename'])), cv2.COLOR_BGR2RGB)


def bar(ax, gid, whole=True, um=50):
    px = um * SOURCE_PX_PER_UM[META[gid]['image_name']] * (SCALE[gid] if whole else 1.0)
    ax.plot([88 - px, 88], [88, 88], color='white', lw=2.2, solid_capstyle='butt')


def frame(ax, colour, title=None, size=11):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(colour); s.set_linewidth(2.2)
    if title:
        ax.set_title(title, fontsize=size, fontweight='bold', color=colour, pad=3)


def diameter_um(gid):
    g = GEO[gid]
    return 2 * np.sqrt(g['area_px'] / SOURCE_PX_PER_UM[g['image']] ** 2 / np.pi)


# ---------------------------------------------------------------- Fig. 1(c): same grains as before
def fig1c():
    pref = [g for g in META if 'WT13-ES0023' in g['image_name']]
    chosen = {}
    for c in CL:
        cands = [g for g in pref if g['label'] == c] or [g for g in META if g['label'] == c]
        np.random.seed(42); np.random.shuffle(cands)
        for g in cands:
            p = cv2.imread(str(OLD / g['patch_filename']))
            if p is not None and np.count_nonzero(p.sum(2)) / p[..., 0].size > 0.20:
                chosen[c] = g['grain_id']; break
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.7))
    for ax, c in zip(axes.flat, CL):
        ax.imshow(load(NEW, chosen[c])); bar(ax, chosen[c]); frame(ax, COL[c], c)
    fig.tight_layout(); fig.savefig(OUT / '1c_wholegrain.png', bbox_inches='tight', dpi=300); plt.close(fig)
    return chosen


# ---------------------------------------------------------------- Fig. 2: same random rule as before
def fig2():
    random.seed(42)
    grains = json.load(open('data/processed/train_split.json'))['grains']
    by = {c: [g for g in grains if g['label'] == c] for c in CL}
    fig, axes = plt.subplots(4, 3, figsize=(3 * 2.2, 4 * 2.2))
    for r, c in enumerate(CL):
        for k, g in enumerate(random.sample(by[c], 3)):
            ax = axes[r, k]; ax.imshow(load(NEW, g['grain_id'])); bar(ax, g['grain_id']); ax.axis('off')
            if k == 0:
                ax.text(-0.20, 0.98, 'ABCD'[r], transform=ax.transAxes, fontsize=13, fontweight='bold',
                        ha='left', va='top', clip_on=False)
    fig.tight_layout(); fig.savefig(OUT / 'fig2_patches_wholegrain.png', bbox_inches='tight', dpi=300); plt.close(fig)


# ---------------------------------------------------------------- centroid vs whole-grain patches
def fig_patch_comparison():
    picks = []
    for c in ['Intraclast', 'Ooid', 'Broken ooid']:
        ids = [g['grain_id'] for g in META if g['label'] == c]
        ids.sort(key=lambda i: GEO[i]['bbox_long_px'])
        picks.append((c, ids[int(0.75 * len(ids))]))            # upper-quartile size, not the extreme
    fig, axes = plt.subplots(2, 3, figsize=(3 * 2.2, 2 * 2.35))
    for k, (c, gid) in enumerate(picks):
        for r, (d, whole, lab) in enumerate([(OLD, False, 'Centroid'), (NEW, True, 'Whole grain')]):
            ax = axes[r, k]; ax.imshow(load(d, gid)); bar(ax, gid, whole)
            frame(ax, COL[c], c if r == 0 else None)
            if k == 0:
                ax.set_ylabel(lab, fontsize=10, fontweight='bold')
    fig.tight_layout(); fig.savefig(OUT / 'fig_patch_comparison.png', bbox_inches='tight', dpi=300); plt.close(fig)
    return picks


# ---------------------------------------------------------------- pooled final-model outputs
def pooled():
    Y, L, G = [], [], []
    for s in FIN:
        z = np.load(f'results/r1/e9/{s}/new.test_logits.npz')
        Y.append(z['y']); L.append(z['logits_tta']); G.append(z['grain_ids'])
    return Y, L, G


def scores(l):
    s1, s2, s3 = (1 / (1 + np.exp(-l[:, i])) for i in range(3))
    return {'Peloid': s1, 'Ooid': (1 - s1) * s2 * s3, 'Broken ooid': (1 - s1) * s2 * (1 - s3),
            'Intraclast': (1 - s1) * (1 - s2)}


def route(l):
    return np.where(l[:, 0] > 0, 0, np.where(l[:, 1] <= 0, 3, np.where(l[:, 2] > 0, 1, 2)))


def fig4():
    Y, L, _ = pooled()
    y, sc = np.concatenate(Y), scores(np.concatenate(L))
    fig, axes = plt.subplots(2, 2, figsize=(8, 7)); out = {}
    for i, (c, ax) in enumerate(zip(CL, axes.flat)):
        t = (y == i).astype(int)
        pr, rc, _ = precision_recall_curve(t, sc[c])
        ap_split = [average_precision_score((yy == i).astype(int), scores(ll)[c]) for yy, ll in zip(Y, L)]
        out[c] = dict(ap_pooled=float(average_precision_score(t, sc[c])), ap_mean=float(np.mean(ap_split)),
                      ap_sd=float(np.std(ap_split, ddof=1)), n=int(t.sum()))
        ax.plot(rc, pr, color=COL[c], lw=2); ax.fill_between(rc, pr, alpha=0.12, color=COL[c])
        ax.set_title(f'{c}  (N={t.sum()}, AP={np.mean(ap_split):.2f} $\\pm$ {np.std(ap_split, ddof=1):.2f})',
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Recall', fontsize=9); ax.set_ylabel('Precision', fontsize=9)
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
        ch = t.mean(); ax.axhline(ch, color='#999999', lw=1, ls='--', label=f'Chance ({ch:.3f})'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'fig4_pr_final.pdf', bbox_inches='tight', dpi=300); plt.close(fig)
    return out


def fig6():
    Y, L, G = pooled()
    y, l, g = np.concatenate(Y), np.concatenate(L), np.concatenate(G)
    p, sc = route(l), scores(l)
    rows = []
    for true, pred, key, lab in [(0, 3, 'Intraclast', 'Peloid predicted as intraclast'),
                                 (3, 0, 'Peloid', 'Intraclast predicted as peloid')]:
        idx = np.where((y == true) & (p == pred))[0]
        idx = idx[np.argsort(-sc[key][idx])]
        seen, pick = set(), []
        for j in idx:                                   # strongest errors, distinct grains and micrographs
            gid = int(g[j]); img = META[gid]['image_name']
            if gid in seen or img in {META[q]['image_name'] for q in pick}:
                continue
            seen.add(gid); pick.append(gid)
            if len(pick) == 4:
                break
        rows.append((lab, pick, COL[CL[true]]))
    fig, axes = plt.subplots(2, 4, figsize=(4 * 2.2, 2 * 2.5))
    for r, (lab, pick, colour) in enumerate(rows):
        for k in range(4):
            ax = axes[r, k]
            if k >= len(pick):
                ax.axis('off'); continue
            gid = pick[k]; ax.imshow(load(NEW, gid)); bar(ax, gid); frame(ax, colour)
            ax.set_xlabel(f'{diameter_um(gid):.0f} $\\mu$m, {SOURCE_PX_PER_UM[META[gid]["image_name"]]:.2f} px/$\\mu$m',
                          fontsize=8)
        axes[r, 0].set_ylabel(lab.replace(' predicted', '\npredicted'), fontsize=9, fontweight='bold')
    fig.tight_layout(); fig.savefig(OUT / 'fig6_misclass_final.png', bbox_inches='tight', dpi=300); plt.close(fig)
    return rows


if __name__ == '__main__':
    info = dict(fig1c=fig1c(), fig2=fig2(),
                comparison=fig_patch_comparison(), pr=fig4(), misclass=fig6())
    json.dump(info, open('results/r1/summary/figures.json', 'w'), indent=1, default=str)
    print(json.dumps(info['pr'], indent=1))
