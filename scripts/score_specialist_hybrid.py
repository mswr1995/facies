"""
Compose the hierarchical stage-1 gate with the trained 3-class non-peloid
specialist, and compare against every earlier configuration on the same
10 repeated splits.

Consumes:
  results/hybrid_gate/raw_scores.json         (gate + flat + hier stage logits)
  results/hybrid_gate/specialist_scores.json  (3-class specialist probabilities)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

CLASS_NAMES = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
SUB_TO_GLOBAL = np.array([1, 2, 3])


def hier_tree(s1, s2, s3):
    pred = np.zeros(len(s1), dtype=int)
    peloid = s1 > 0
    pred[peloid] = 0
    non = ~peloid
    pred[non & (s2 <= 0)] = 3
    ooid_like = non & (s2 > 0)
    pred[ooid_like & (s3 > 0)] = 1
    pred[ooid_like & (s3 <= 0)] = 2
    return pred


def flat_subtree(logits):
    return SUB_TO_GLOBAL[logits[:, 1:].argmax(axis=1)]


def compose(gate_is_peloid, subtree_pred):
    return np.where(gate_is_peloid, 0, subtree_pred)


def score(true, pred):
    return {
        'ba': balanced_accuracy_score(true, pred),
        'oa': float((true == pred).mean()),
        'recall': [float((pred[true == i] == i).mean()) for i in range(4)],
        'cm': confusion_matrix(true, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def main(args):
    raw = json.load(open('results/hybrid_gate/raw_scores.json'))
    spec = json.load(open(args.specialist))

    configs, cms = {}, {}
    val_pick = []
    for seed in range(args.num_seeds):
        d = {k: np.array(v) for k, v in raw[str(seed)].items()}
        t = d['true']
        fl, flt = d['flat_logits'], d['flat_logits_tta']
        s1, s2, s3 = d['hier_s1'], d['hier_s2'], d['hier_s3']
        s1t, s2t, s3t = d['hier_s1_tta'], d['hier_s2_tta'], d['hier_s3_tta']
        gate = s1t > 0  # hierarchical stage-1 gate, TTA

        sp = spec[str(seed)]
        bal = np.array(sp['balanced']['probs_tta'])
        wei = np.array(sp['weighted']['probs_tta'])
        bal_p = np.array(sp['balanced']['probs'])
        wei_p = np.array(sp['weighted']['probs'])

        # per-seed strategy choice by VALIDATION BA only
        best = 'balanced' if sp['balanced']['val_ba'] >= sp['weighted']['val_ba'] else 'weighted'
        val_pick.append(best)
        sel = np.array(sp[best]['probs_tta'])

        variants = {
            'A_flat':                      fl.argmax(axis=1),
            'B2_hier_tta':                 hier_tree(s1t, s2t, s3t),
            'D2_hiergate_flatsub_tta':     compose(gate, flat_subtree(flt)),
            'F_spec_balanced':             compose(gate, SUB_TO_GLOBAL[bal_p.argmax(1)]),
            'F_spec_weighted':             compose(gate, SUB_TO_GLOBAL[wei_p.argmax(1)]),
            'F_spec_balanced_tta':         compose(gate, SUB_TO_GLOBAL[bal.argmax(1)]),
            'F_spec_weighted_tta':         compose(gate, SUB_TO_GLOBAL[wei.argmax(1)]),
            'F_spec_valselected_tta':      compose(gate, SUB_TO_GLOBAL[sel.argmax(1)]),
            'G_oraclegate_spec_tta':       compose(t == 0, SUB_TO_GLOBAL[sel.argmax(1)]),
        }
        for name, pred in variants.items():
            r = score(t, pred)
            configs.setdefault(name, []).append(r)
            cms.setdefault(name, []).append(np.array(r['cm']))

    print(f'\n{"="*106}')
    print(f'{"config":30s} {"BA mean±std":>15s} {"OA mean±std":>15s}   '
          f'{"Pel":>6s} {"Ooid":>6s} {"Brok":>6s} {"Intra":>6s}')
    print('=' * 106)
    summary = {}
    for name, runs in configs.items():
        ba = np.array([r['ba'] for r in runs])
        oa = np.array([r['oa'] for r in runs])
        rec = np.array([r['recall'] for r in runs])
        print(f'{name:30s} {ba.mean()*100:7.2f}±{ba.std()*100:5.2f} '
              f'{oa.mean()*100:7.2f}±{oa.std()*100:5.2f}   '
              + ' '.join(f'{v*100:6.1f}' for v in rec.mean(axis=0)))
        summary[name] = {
            'ba_mean': float(ba.mean()), 'ba_std': float(ba.std()),
            'oa_mean': float(oa.mean()), 'oa_std': float(oa.std()),
            'ba_per_seed': ba.tolist(),
            'recall_mean': rec.mean(axis=0).tolist(),
            'recall_std': rec.std(axis=0).tolist(),
            'summed_cm': np.sum(cms[name], axis=0).tolist(),
        }

    print(f'\nval-selected strategy per seed: {val_pick}')

    for ref in ['B2_hier_tta', 'A_flat']:
        base = np.array(summary[ref]['ba_per_seed'])
        print(f'\nPaired BA deltas vs {ref}:')
        for name in summary:
            if name == ref:
                continue
            d = np.array(summary[name]['ba_per_seed']) - base
            p = stats.wilcoxon(d).pvalue if np.any(d) else 1.0
            print(f'  {name:30s} {d.mean()*100:+6.2f} pp  wins {int((d>0).sum())}/10  p={p:.4f}')

    print('\nSummed confusion matrix, F_spec_valselected_tta (10 seeds, rows=true):')
    cm = np.array(summary['F_spec_valselected_tta']['summed_cm'])
    print(f'{"":>14}' + ''.join(f'{c[:9]:>11}' for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f'{c:>14}' + ''.join(f'{cm[i,j]:>11}' for j in range(4)))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out, 'w'), indent=2)
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_seeds', type=int, default=10)
    p.add_argument('--specialist', default='results/hybrid_gate/specialist_scores.json')
    p.add_argument('--output', default='results/hybrid_gate/specialist_summary.json')
    args = p.parse_args()
    main(args)
