"""
Generate Figure 1 as three separate panels with scale bars, matching the
journal's subfigure layout (figs/1a.png, 1b.png, 1c.png):
  a — raw PPL micrograph crop
  b — same crop with LabelMe polygon annotations coloured by class
  c — 2x2 grid of masked grain patches (one per class)
Scale: WT13-ES0023 burned-in 1 mm bar ~= 280 px (same table as Figure 2).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

from generate_figures import SOURCE_PX_PER_UM, add_scale_bar

RAW_DIR     = Path('data/raw')
PATCHES_DIR = Path('data/processed/patches')
META_PATH   = Path('data/processed/grain_metadata.json')
OUT_DIR     = Path('figs_out')

IMAGE_NAME = 'WT13-ES0023'
CROP = (300, 250, 800, 650)   # x0, y0, x1, y1 — same window as fig1_pipeline
CROP_BAR_UM = 500

CLASS_NAMES  = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
CLASS_COLORS = {
    'Peloid':      '#4C72B0',
    'Ooid':        '#DD8452',
    'Broken ooid': '#55A868',
    'Intraclast':  '#C44E52',
}


def crop_scale_bar(ax, width, height):
    bar_px = CROP_BAR_UM * SOURCE_PX_PER_UM[IMAGE_NAME]
    x0 = 0.04 * width
    y = height - 0.06 * height
    ax.plot([x0, x0 + bar_px], [y, y], color='white', lw=4,
            solid_capstyle='butt',
            path_effects=[pe.Stroke(linewidth=6, foreground='black'), pe.Normal()])


def main():
    OUT_DIR.mkdir(exist_ok=True)
    img = cv2.cvtColor(cv2.imread(str(RAW_DIR / f'{IMAGE_NAME}.jpg')), cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = CROP
    crop = img[y0:y1, x0:x1]
    w, h = x1 - x0, y1 - y0

    with open(RAW_DIR / f'{IMAGE_NAME}.json') as f:
        ann = json.load(f)
    polys = []
    for shape in ann['shapes']:
        pts = np.array(shape['points'])
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        if x0 < cx < x1 and y0 < cy < y1:
            polys.append((shape['label'], pts - np.array([x0, y0])))

    # Panel a
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(crop)
    crop_scale_bar(ax, w, h)
    ax.axis('off')
    fig.savefig(OUT_DIR / '1a.png', bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close(fig)

    # Panel b
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(crop)
    for label, pts in polys:
        color = CLASS_COLORS.get(label, '#888888')
        ax.add_patch(plt.Polygon(pts, closed=True, edgecolor=color,
                                 facecolor=color, linewidth=1.2, alpha=0.30))
        ax.add_patch(plt.Polygon(pts, closed=True, edgecolor=color,
                                 facecolor='none', linewidth=1.4, alpha=0.85))
    handles = [mpatches.Patch(facecolor=CLASS_COLORS[c], edgecolor='white',
                              linewidth=0.5, label=c, alpha=0.85)
               for c in CLASS_NAMES]
    ax.legend(handles=handles, loc='lower right', fontsize=9, framealpha=0.75,
              edgecolor='#cccccc', borderpad=0.5, labelspacing=0.25)
    crop_scale_bar(ax, w, h)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis('off')
    fig.savefig(OUT_DIR / '1b.png', bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close(fig)

    # Panel c — same patch selection rule as generate_pipeline_figure.py
    with open(META_PATH) as f:
        grains = json.load(f)
    preferred = [g for g in grains if IMAGE_NAME in g['image_name']]
    chosen = {}
    for cls in CLASS_NAMES:
        cands = [g for g in preferred if g['label'] == cls] or \
                [g for g in grains if g['label'] == cls]
        np.random.seed(42)
        np.random.shuffle(cands)
        for g in cands:
            p = cv2.imread(str(PATCHES_DIR / g['patch_filename']))
            if p is None:
                continue
            if np.count_nonzero(p.sum(axis=2)) / (p.shape[0] * p.shape[1]) > 0.20:
                chosen[cls] = (cv2.cvtColor(p, cv2.COLOR_BGR2RGB), g['image_name'])
                break

    fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.7))
    for ax, cls in zip(axes.flat, CLASS_NAMES):
        patch, image_name = chosen[cls]
        ax.imshow(patch)
        add_scale_bar(ax, image_name)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(CLASS_COLORS[cls])
            spine.set_linewidth(2.2)
        ax.set_title(cls, fontsize=11, fontweight='bold',
                     color=CLASS_COLORS[cls], pad=3)
        print(f'{cls}: {image_name}')
    fig.tight_layout()
    fig.savefig(OUT_DIR / '1c.png', bbox_inches='tight', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
