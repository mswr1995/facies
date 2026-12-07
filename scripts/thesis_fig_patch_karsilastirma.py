"""Thesis Fig. 4.2: centroid vs whole-grain patch, with the crop windows shown on the micrograph.

Same three grains as the IEEE figure (upper-quartile bbox size per class, scripts/r1/make_figures.py).
Row 1: micrograph around the grain, polygon outline, centroid window (96x96 px, dashed) and whole-grain
window (1.1 x longest bbox side, solid). Rows 2-3: the patches the models see. Scale bars 50 um.

    python scripts/thesis_fig_patch_karsilastirma.py
Output: Thesis/sekiller/patch_karsilastirma.png
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from generate_figures import SOURCE_PX_PER_UM  # noqa: E402
from src.data.labelme_loader import load_all_annotations, load_image_from_labelme, load_labelme_json  # noqa: E402

TIMES = '/System/Library/Fonts/Supplemental/Times New Roman.ttf'
font_manager.fontManager.addfont(TIMES)
plt.rcParams['font.family'] = font_manager.FontProperties(fname=TIMES).get_name()

RAW = ROOT / 'data/raw'
META = json.load(open(ROOT / 'data/processed/grain_metadata.json'))
GEO = {g['grain_id']: g for g in json.load(open(ROOT / 'results/r1/final/grain_geometry.json'))}
SCALE = {g['grain_id']: g['scale'] for g in json.load(open(ROOT / 'data/processed/patches_fitall/crop_info.json'))['grains']}
TR = {'Intraclast': 'İntraklast', 'Ooid': 'Ooid', 'Broken ooid': 'Kırık ooid'}
C_CENT, C_WHOLE = '#ffd400', '#00d0ff'


def patch(d, gid):
    return cv2.cvtColor(cv2.imread(str(ROOT / 'data/processed' / d / META[gid]['patch_filename'])), cv2.COLOR_BGR2RGB)


def bar(ax, px, n):
    """50 um bar of px pixels, bottom right of an n x n panel."""
    m = 0.08 * n
    ax.plot([n - m - px, n - m], [n - m, n - m], color='white', lw=2.4, solid_capstyle='butt')


def main():
    picks = []
    for c in ['Intraclast', 'Ooid', 'Broken ooid']:   # same rule as the IEEE figure
        ids = sorted((g['grain_id'] for g in META if g['label'] == c), key=lambda i: GEO[i]['bbox_long_px'])
        picks.append((c, ids[int(0.75 * len(ids))]))

    ann = load_all_annotations(RAW, filter_classes=True)
    fig, axes = plt.subplots(3, 3, figsize=(6.6, 6.9))
    for k, (c, gid) in enumerate(picks):
        m = META[gid]
        g = ann[m['image_name']][m['grain_idx']]
        assert g['label'] == c and list(g['centroid']) == list(m['centroid']), gid
        img = load_image_from_labelme(load_labelme_json(RAW / f"{m['image_name']}.json"), RAW)
        pxum = SOURCE_PX_PER_UM[m['image_name']]
        pts = np.asarray(g['points'], float)
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        side = 1.1 * max(x1 - x0, y1 - y0)
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = m['centroid']

        # row 1: context
        view = 1.35 * max(side, 96)
        L, T = int(bx - view / 2), int(by - view / 2)
        n = int(view)
        ctx = np.zeros((n, n, 3), np.uint8)
        h, w = img.shape[:2]
        sx0, sy0, sx1, sy1 = max(0, L), max(0, T), min(w, L + n), min(h, T + n)
        ctx[sy0 - T:sy1 - T, sx0 - L:sx1 - L] = img[sy0:sy1, sx0:sx1]
        ax = axes[0, k]; ax.imshow(ctx)
        ax.add_patch(Polygon(pts - [L, T], closed=True, fill=False, ec='white', lw=0.8))
        ax.add_patch(Rectangle((cx - 48 - L, cy - 48 - T), 96, 96, fill=False, ec=C_CENT, lw=1.6, ls='--'))
        ax.add_patch(Rectangle((bx - side / 2 - L, by - side / 2 - T), side, side, fill=False, ec=C_WHOLE, lw=1.6))
        bar(ax, 50 * pxum, n)
        ax.set_title(TR[c], fontsize=12, fontweight='bold', pad=4)

        # rows 2-3: patches
        axes[1, k].imshow(patch('patches', gid)); bar(axes[1, k], 50 * pxum, 96)
        axes[2, k].imshow(patch('patches_fitall', gid)); bar(axes[2, k], 50 * pxum * SCALE[gid], 96)

    for r, lab in enumerate(['Mikrograf', 'Centroid patch', 'Whole-grain patch']):
        axes[r, 0].set_ylabel(lab, fontsize=11.5)
    edge = {1: C_CENT, 2: C_WHOLE}
    for r in range(3):
        for k in range(3):
            ax = axes[r, k]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(edge.get(r, '0.4')); s.set_linewidth(2.0 if r else 0.8)
                if r == 1: s.set_linestyle('--')
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    out = ROOT / 'Thesis/sekiller/patch_karsilastirma.png'
    fig.savefig(out, dpi=300, bbox_inches='tight'); plt.close(fig)
    print(out, picks)


if __name__ == '__main__':
    main()
