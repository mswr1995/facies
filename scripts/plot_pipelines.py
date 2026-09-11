"""Draw each classification pipeline as a decision tree.

Three figures, one per model:
  fig_pipeline_hierarchical  three cascaded binary heads (current manuscripts)
  fig_pipeline_flat          single 4-way softmax (baseline)
  fig_pipeline_hybrid        hierarchical Stage-1 gate + flat non-peloid subtree

Numbers come from results/hybrid_gate/summary.json (10 repeated stratified
splits). Run scripts/hybrid_gate_experiment.py first if it is missing.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42,
})

INK = '#1a1a1a'
GREY = '#8a8a8a'
HIER = '#2f5d8c'
FLAT = '#b5651d'
LEAF = '#2e6b4f'
NEUTRAL = '#4a4a4a'
HIER_BG, FLAT_BG, LEAF_BG = '#eaf1f8', '#fbf0e4', '#e9f2ed'


# ------------------------------------------------------------------ drawing

def box(ax, x, y, w, h, text, edge, face='white', fs=9, weight='normal',
        lw=1.4, ls='solid'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle='round,pad=0.02,rounding_size=0.12',
                                linewidth=lw, linestyle=ls, edgecolor=edge,
                                facecolor=face, zorder=2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=INK,
            zorder=3, weight=weight, linespacing=1.45)


def arrow(ax, p0, p1, color=NEUTRAL, ls='solid', lw=1.3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=13,
                                 linewidth=lw, linestyle=ls, color=color,
                                 shrinkA=0, shrinkB=0, zorder=1))


def elbow(ax, p0, p1, color=NEUTRAL, ls='solid', lw=1.3, label=None,
          lside='left', lfs=8.5):
    """Down from p0, across, then down into p1."""
    ymid = (p0[1] + p1[1]) / 2
    ax.plot([p0[0], p0[0]], [p0[1], ymid], color=color, ls=ls, lw=lw, zorder=1)
    ax.plot([p0[0], p1[0]], [ymid, ymid], color=color, ls=ls, lw=lw, zorder=1)
    arrow(ax, (p1[0], ymid), p1, color=color, ls=ls, lw=lw)
    if label:
        ax.text(p1[0], (ymid + p1[1]) / 2, label,
                ha='right' if lside == 'left' else 'left', va='center',
                fontsize=lfs, color=color, weight='bold',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none'),
                zorder=4)


def header(ax, title, subtitle, ytitle, ysub):
    ax.text(5, ytitle, title, ha='center', va='center', fontsize=13.5,
            weight='bold', color=INK)
    ax.text(5, ysub, subtitle, ha='center', va='center', fontsize=9.5,
            color=GREY)


def front_end(ax, y_in, y_ita):
    box(ax, 5, y_in, 4.9, 0.52, 'Masked grain patch, 96 $\\times$ 96 px',
        NEUTRAL, '#f4f4f4', fs=10)
    arrow(ax, (5, y_in - 0.26), (5, y_ita + 0.26))
    box(ax, 5, y_ita, 5.6, 0.52,
        'Inference-time augmentation: 6 orientations, logits averaged',
        NEUTRAL, '#f4f4f4', fs=10)


def results_strip(ax, summary, rows, y_top):
    """rows: (label, summary key, highlight)."""
    cols = [6.25, 7.35, 8.06, 8.65, 9.22, 9.82]
    ax.plot([0.45, 9.55], [y_top, y_top], color='#dcdcdc', lw=1)
    ax.text(0.45, y_top - 0.28, '10 repeated stratified splits, mean $\\pm$ std',
            ha='left', va='center', fontsize=9.5, weight='bold', color=INK)

    hdr = y_top - 0.64
    ax.text(0.45, hdr, 'configuration', ha='left', va='center', fontsize=8.2,
            color=GREY)
    for lbl, x in zip(('BA', 'OA', 'Peloid', 'Ooid', 'Broken', 'Intra.'), cols):
        ax.text(x, hdr, lbl, ha='center', va='center', fontsize=8.2, color=GREY)

    y = hdr - 0.32
    for label, key, best in rows:
        v = summary[key]
        w = 'bold' if best else 'normal'
        c = LEAF if best else INK
        ax.text(0.45, y, label, ha='left', va='center', fontsize=8.6, color=c,
                weight=w)
        vals = [f"{v['ba_mean']*100:.2f} $\\pm$ {v['ba_std']*100:.2f}",
                f"{v['oa_mean']*100:.1f}"] + \
               [f"{r*100:.1f}" for r in v['recall_mean']]
        for cx, val in zip(cols, vals):
            ax.text(cx, y, val, ha='center', va='center', fontsize=8.4,
                    color=c, weight=w)
        y -= 0.34
    return y


def canvas(figsize, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10)
    ax.set_ylim(*ylim)
    ax.axis('off')
    return fig, ax


# ------------------------------------------------------------------ figures

def draw_hierarchical(s):
    fig, ax = canvas((9.6, 11.4), (0.55, 12.6))
    header(ax, 'Hierarchical model  —  three cascaded binary decisions',
           'One shared backbone; each head is trained on the sub-population '
           'that reaches it', 12.25, 11.9)
    front_end(ax, 11.3, 10.45)

    arrow(ax, (5, 10.19), (5, 9.82))
    box(ax, 5, 9.42, 4.6, 0.66,
        'ResNet-18 backbone\nshared 512-d feature vector',
        HIER, HIER_BG, fs=9.5, weight='bold')
    # stage 1
    elbow(ax, (5, 9.09), (2.7, 8.32), color=HIER)
    box(ax, 2.7, 7.92, 3.3, 0.9,
        'Stage 1   ($\\alpha = 0.25$)\nPeloid vs. Non-peloid   ($s_1 > 0$)',
        HIER, 'white', fs=9.5, weight='bold', lw=1.8)
    elbow(ax, (2.7, 7.47), (1.05, 6.28), color=HIER, label='yes')
    box(ax, 1.05, 5.96, 1.8, 0.62, 'Peloid', LEAF, LEAF_BG, fs=10, weight='bold')

    # stage 2
    elbow(ax, (2.7, 7.47), (5.35, 6.34), color=HIER, label='no', lside='right')
    box(ax, 5.35, 5.94, 3.3, 0.9,
        'Stage 2   ($\\alpha = 0.50$)\nOoid-like vs. Intraclast   ($s_2 > 0$)',
        HIER, 'white', fs=9.5, weight='bold', lw=1.8)
    elbow(ax, (5.35, 5.49), (3.55, 4.30), color=HIER, label='no')
    box(ax, 3.55, 3.98, 1.9, 0.62, 'Intraclast', LEAF, LEAF_BG, fs=10,
        weight='bold')

    # stage 3
    elbow(ax, (5.35, 5.49), (7.75, 4.36), color=HIER, label='yes', lside='right')
    box(ax, 7.75, 3.96, 3.3, 0.9,
        'Stage 3   ($\\alpha = 0.75$)\nIntact vs. Broken ooid   ($s_3 > 0$)',
        HIER, 'white', fs=9.5, weight='bold', lw=1.8)
    elbow(ax, (7.75, 3.51), (6.55, 2.48), color=HIER, label='yes')
    box(ax, 6.55, 2.16, 1.7, 0.62, 'Ooid', LEAF, LEAF_BG, fs=10, weight='bold')
    elbow(ax, (7.75, 3.51), (8.95, 2.48), color=HIER, label='no', lside='right')
    box(ax, 8.95, 2.16, 1.9, 0.62, 'Broken ooid', LEAF, LEAF_BG, fs=10,
        weight='bold')

    ax.text(0.45, 2.30, 'All three heads are evaluated on every grain; the\n'
                        'cascade is applied to their outputs at inference.\n\n'
                        'Focal Loss, $\\gamma = 2.0$ at every head.\n'
                        '15$\\times$ broken-ooid oversampling.\n'
                        'Four-phase curriculum, 50 epochs.',
            ha='left', va='center', fontsize=8.4, color=GREY, linespacing=1.7)

    results_strip(ax, s, [
        ('Hierarchical, no ITA', 'B_hier_no_tta', False),
        ('Hierarchical + ITA  (current manuscripts)', 'B2_hier_tta', True),
    ], 1.5)
    return fig


def draw_flat(s):
    fig, ax = canvas((9.6, 8.2), (0.55, 9.6))
    header(ax, 'Flat baseline  —  one 4-way decision',
           'No branching, no focal loss, no oversampling '
           '(scripts/flat_baseline.py)', 9.25, 8.9)
    front_end(ax, 8.3, 7.45)

    arrow(ax, (5, 7.19), (5, 6.82))
    box(ax, 5, 6.42, 4.6, 0.66,
        'ResNet-18 backbone\nshared 512-d feature vector',
        FLAT, FLAT_BG, fs=9.5, weight='bold')

    arrow(ax, (5, 6.09), (5, 5.72), color=FLAT)
    box(ax, 5, 5.32, 4.2, 0.9,
        'Linear(512 $\\rightarrow$ 4) + softmax\n$\\arg\\max$ over all 4 logits',
        FLAT, 'white', fs=9.5, weight='bold', lw=1.8)

    for x, name in ((1.55, 'Peloid'), (3.85, 'Ooid'),
                    (6.15, 'Broken ooid'), (8.45, 'Intraclast')):
        elbow(ax, (5, 4.87), (x, 3.78), color=FLAT)
        box(ax, x, 3.46, 1.95, 0.62, name, LEAF, LEAF_BG, fs=9.5, weight='bold')

    ax.text(5, 2.86, 'A single decision, so the 87% peloid prior applies to '
                     'every class at once:\nhigh peloid recall, and the rare '
                     'classes absorbed into it.',
            ha='center', va='center', fontsize=8.6, color=GREY, linespacing=1.7)

    results_strip(ax, s, [
        ('Flat, no ITA', 'A_flat', False),
        ('Flat + ITA', 'A2_flat_tta', True),
    ], 2.25)
    return fig


def draw_hybrid(s):
    fig, ax = canvas((9.6, 11.2), (0.55, 12.4))
    header(ax, 'Hybrid pipeline: hierarchical gate $\\rightarrow$ flat subtree',
           'Stage-1 decision taken by the hierarchical model; the three '
           'non-peloid classes by the flat model', 12.05, 11.68)
    front_end(ax, 11.05, 10.18)

    # Fan-out, not a decision: every grain is run through both networks.
    # Drawn dotted and labelled so it does not read as a yes/no branch.
    elbow(ax, (5, 9.92), (2.55, 9.40), color=GREY, ls=(0, (1.6, 2.2)))
    elbow(ax, (5, 9.92), (7.45, 9.40), color=GREY, ls=(0, (1.6, 2.2)))
    ax.text(5, 9.55, 'both networks are run on every grain — separate weights,\n'
                     'nothing is decided yet at this point',
            ha='center', va='center', fontsize=8.2, color=GREY, style='italic',
            linespacing=1.5,
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none'), zorder=4)
    box(ax, 2.55, 8.86, 4.0, 0.86,
        'Hierarchical ResNet-18\nshared backbone (512-d) + 3 binary heads',
        HIER, HIER_BG, fs=9.5, weight='bold')
    box(ax, 7.45, 8.86, 4.0, 0.86, 'Flat ResNet-18\n4-way softmax head',
        FLAT, FLAT_BG, fs=9.5, weight='bold')
    ax.text(2.55, 8.16, 'Heads 2 and 3 computed but discarded', ha='center',
            va='center', fontsize=8.2, color=GREY, style='italic')
    ax.text(7.45, 8.16, 'Peloid logit discarded', ha='center', va='center',
            fontsize=8.2, color=GREY, style='italic')

    arrow(ax, (2.55, 7.98), (2.55, 7.42), color=HIER)
    box(ax, 2.55, 6.98, 4.0, 0.9,
        'GATE  —  Stage-1 head\nPeloid vs. Non-peloid   ($s_1 > 0$)',
        HIER, 'white', fs=10, weight='bold', lw=1.9)
    ax.text(0.55, 7.72, 'the tree starts here', ha='left', va='center',
            fontsize=8.2, color=HIER, style='italic')

    elbow(ax, (2.55, 6.53), (1.35, 4.62), color=HIER, label='yes')
    box(ax, 1.35, 4.28, 1.9, 0.62, 'Peloid', LEAF, LEAF_BG, fs=10.5,
        weight='bold')
    elbow(ax, (2.55, 6.53), (6.35, 5.72), color=HIER)
    ax.text(4.6, 6.2, 'no  (non-peloid)', ha='center', va='center', fontsize=9,
            color=HIER, weight='bold',
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none'), zorder=4)

    ax.plot([9.45, 9.45], [8.43, 5.32], color=FLAT, ls=(0, (4, 3)), lw=1.3, zorder=1)
    ax.plot([7.45, 9.45], [8.43, 8.43], color=FLAT, ls=(0, (4, 3)), lw=1.3, zorder=1)
    arrow(ax, (9.45, 5.32), (8.35, 5.32), color=FLAT, ls=(0, (4, 3)))
    ax.text(9.62, 6.9, 'flat logits', rotation=90, ha='center', va='center',
            fontsize=8.5, color=FLAT)
    box(ax, 6.35, 5.32, 4.0, 0.9,
        'SUBTREE  —  flat model\n$\\arg\\max$ over the 3 non-peloid logits',
        FLAT, 'white', fs=10, weight='bold', lw=1.9)

    for x, name in ((4.55, 'Ooid'), (6.35, 'Broken ooid'), (8.15, 'Intraclast')):
        elbow(ax, (6.35, 4.87), (x, 4.0), color=FLAT)
        box(ax, x, 3.66, 1.66, 0.62, name, LEAF, LEAF_BG, fs=9.5, weight='bold')

    results_strip(ax, s, [
        ('Flat ResNet-18 + ITA', 'A2_flat_tta', False),
        ('Hierarchical + ITA  (current manuscripts)', 'B2_hier_tta', False),
        ('Flat gate + hierarchical subtree  (as suggested)',
         'C_flatgate_hiersub_tta', False),
        ('Hierarchical gate + flat subtree  (this figure)',
         'D2_hiergate_tta_flatsub_tta', True),
        ('Oracle gate + flat subtree  (ceiling — uses true labels, not a model)',
         'E2_oraclegate_flatsub_tta', False),
    ], 3.06)
    return fig


def main():
    s = json.load(open('results/hybrid_gate/summary.json'))
    out = Path('figs')
    out.mkdir(exist_ok=True)
    for name, fn in (('hierarchical', draw_hierarchical),
                     ('flat', draw_flat),
                     ('hybrid', draw_hybrid)):
        fig = fn(s)
        stem = out / f'fig_pipeline_{name}'
        fig.savefig(f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(f'{stem}.png', dpi=200, bbox_inches='tight',
                    facecolor='white')
        plt.close(fig)
        print(f'wrote {stem}.pdf and .png')


if __name__ == '__main__':
    main()
