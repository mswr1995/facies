"""Rebuild the annotated micrograph and class examples from the repository root."""
import json
import random
from pathlib import Path

from generate_fig1_panels import (CLASS_COLORS, CLASS_NAMES, CROP, CROP_BAR_UM,
                                  IMAGE_NAME, RAW_DIR, SOURCE_PX_PER_UM)
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import Patch
import numpy as np

OUT = Path('Thesis/sekiller')
TR = dict(zip(CLASS_NAMES, ['Peloid', 'Sağlam ooid', 'Kırık ooid', 'İntraklast']))


def micrograph():
    x, y, right, bottom = CROP
    img = plt.imread(RAW_DIR / f'{IMAGE_NAME}.jpg')[y:bottom, x:right]
    h, w = img.shape[:2]
    ann = json.loads((RAW_DIR / f'{IMAGE_NAME}.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.54))
    fig.subplots_adjust(0, 0, 1, 1, wspace=.02)
    for ax in axes:
        ax.imshow(img)
        ax.axis('off')
        ax.set_autoscale_on(False)
        start = .04*w
        ax.plot([start, start + CROP_BAR_UM*SOURCE_PX_PER_UM[IMAGE_NAME]], [.94*h]*2,
                color='white', lw=2.6, solid_capstyle='butt',
                path_effects=[patheffects.withStroke(linewidth=4, foreground='black')])
    for shape in ann['shapes']:
        pts = np.array(shape['points']) - [x, y]
        cx, cy = pts.mean(axis=0)
        if 0 < cx < w and 0 < cy < h:
            color = CLASS_COLORS[shape['label']]
            axes[1].add_patch(plt.Polygon(pts, fc=color, ec='none', alpha=.3))
            axes[1].add_patch(plt.Polygon(pts, fc='none', ec=color, lw=.9))
    fig.legend(handles=[Patch(color=CLASS_COLORS[c], label=TR[c]) for c in CLASS_NAMES],
               loc='upper center', bbox_to_anchor=(.5, 0), ncol=4, frameon=False,
               fontsize=12, handlelength=1.2, handletextpad=.45, borderaxespad=0)
    fig.savefig(OUT/'y_etiketleme.pdf', bbox_inches='tight', pad_inches=.01, dpi=300)
    plt.close(fig)


def examples():
    patches = Path('data/processed/patches_fitall')
    grains = json.loads((patches.parent/'train_split.json').read_text())['grains']
    scales = {g['grain_id']: g['scale'] for g in
              json.loads((patches/'crop_info.json').read_text())['grains']}
    rng = random.Random(42)  # same selection as r1/make_figures.py
    fig, axes = plt.subplots(4, 3, figsize=(4.5, 6))
    fig.subplots_adjust(0, 0, 1, 1, hspace=.035, wspace=.035)
    for row, label in zip(axes, CLASS_NAMES):
        samples = rng.sample([g for g in grains if g['label'] == label], 3)
        for ax, g in zip(row, samples):
            ax.imshow(plt.imread(patches/g['patch_filename']), interpolation='nearest')
            ax.axis('off')
            width = 50*SOURCE_PX_PER_UM[g['image_name']]*scales[g['grain_id']]
            assert 0 < width < 91
            ax.plot([91-width, 91], [90, 90], color='white', lw=2, solid_capstyle='butt')
        row[0].text(-.09, .5, TR[label], transform=row[0].transAxes, ha='right',
                    va='center', fontsize=16, color='#203b55')
    fig.savefig(OUT/'y_tane_ornekleri.pdf', bbox_inches='tight', pad_inches=.01, dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    font = Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
    if font.exists():
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'Times New Roman'
                         if font.exists() else 'DejaVu Serif'})
    micrograph()
    examples()
