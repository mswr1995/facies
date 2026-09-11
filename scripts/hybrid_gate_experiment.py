"""
Test the proposed hybrid: flat model as the Peloid/Non-peloid gate, hierarchical
(+TTA) model for the non-peloid subtree.

Dumps per-grain stage probabilities for both models on all 10 repeated splits,
then scores every gate x subtree combination on the same predictions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset_new import GrainDatasetNew
from src.models.hierarchical_model import HierarchicalGrainClassifier
from scripts.flat_baseline import FlatResNet18

CLASS_NAMES = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}


def tta_batch(image):
    """6 geometric orientations, matching exp_combined.apply_tta."""
    return torch.stack([
        image,
        torch.flip(image, dims=[2]),
        torch.flip(image, dims=[1]),
        torch.rot90(image, k=1, dims=[1, 2]),
        torch.rot90(image, k=2, dims=[1, 2]),
        torch.rot90(image, k=3, dims=[1, 2]),
    ])


def dump_seed(seed, device, split='test'):
    """Run both models over one seed's split, return per-grain scores."""
    split_dir = f'data/repeated_splits/seed_{seed:03d}'
    ds = GrainDatasetNew(split=split, split_dir=split_dir)

    hier = HierarchicalGrainClassifier(pretrained=False).to(device)
    hier.load_state_dict(torch.load(
        f'checkpoints/repeated_comparison/seed_{seed:03d}/hierarchical/best_model.pth',
        map_location=device))
    hier.eval()

    flat = FlatResNet18(pretrained=False).to(device)
    flat.load_state_dict(torch.load(
        f'checkpoints/repeated_comparison/seed_{seed:03d}/flat/best_model.pth',
        map_location=device))
    flat.eval()

    out = {k: [] for k in ['true', 'flat_logits', 'flat_logits_tta',
                           'hier_s1', 'hier_s2', 'hier_s3',
                           'hier_s1_tta', 'hier_s2_tta', 'hier_s3_tta']}

    with torch.no_grad():
        for idx in range(len(ds)):
            image, _, metadata = ds[idx]
            out['true'].append(LABEL_MAP[metadata['label']])

            single = image.unsqueeze(0).to(device)
            aug = tta_batch(image).to(device)

            h = hier(single)
            out['hier_s1'].append(h['stage1'].item())
            out['hier_s2'].append(h['stage2'].item())
            out['hier_s3'].append(h['stage3'].item())

            # TTA: mean of logits across orientations (as in exp_combined)
            h_t = hier(aug)
            out['hier_s1_tta'].append(h_t['stage1'].mean().item())
            out['hier_s2_tta'].append(h_t['stage2'].mean().item())
            out['hier_s3_tta'].append(h_t['stage3'].mean().item())

            out['flat_logits'].append(flat(single)[0].cpu().tolist())
            out['flat_logits_tta'].append(
                torch.softmax(flat(aug), dim=1).mean(dim=0).cpu().tolist())

    return {k: np.array(v) for k, v in out.items()}


# ---------------------------------------------------------------- predictors

def hier_tree(s1, s2, s3):
    """Hierarchical decision tree from HierarchicalGrainClassifier.get_predictions."""
    pred = np.zeros(len(s1), dtype=int)
    peloid = s1 > 0
    pred[peloid] = 0
    non = ~peloid
    pred[non & (s2 <= 0)] = 3
    ooid_like = non & (s2 > 0)
    pred[ooid_like & (s3 > 0)] = 1
    pred[ooid_like & (s3 <= 0)] = 2
    return pred


def hier_subtree(s2, s3):
    """Hierarchical stages 2/3 alone, with stage 1 bypassed.

    hier_tree() forces class 0 wherever s1 > 0, so feeding it to compose()
    lets the hierarchical gate leak back in and charges the subtree for
    grains its own stage-1 head rejected. Use this whenever the gate comes
    from somewhere else (oracle, or another model).
    """
    return np.where(s2 <= 0, 3, np.where(s3 > 0, 1, 2))


def flat_pred(logits):
    return logits.argmax(axis=1)


def flat_gate(logits):
    """True where flat says Peloid."""
    return logits.argmax(axis=1) == 0


def flat_subtree(logits):
    """Flat model's fine class, restricted to the 3 non-peloid classes."""
    return np.array([1, 2, 3])[logits[:, 1:].argmax(axis=1)]


def compose(gate_is_peloid, subtree_pred):
    pred = np.where(gate_is_peloid, 0, subtree_pred)
    return pred


def score(true, pred):
    return {
        'ba': balanced_accuracy_score(true, pred),
        'oa': float((true == pred).mean()),
        'recall': [float((pred[true == i] == i).mean()) for i in range(4)],
        'cm': confusion_matrix(true, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def main(args):
    device = 'mps' if torch.backends.mps.is_available() else (
        'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    cache = Path(args.cache)
    if cache.exists() and not args.force:
        raw = {int(k): {kk: np.array(vv) for kk, vv in v.items()}
               for k, v in json.load(open(cache)).items()}
        print(f'Loaded cached scores from {cache}')
    else:
        raw = {}
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            print(f'\n--- seed {seed} ({args.split}) ---')
            raw[seed] = dump_seed(seed, device, args.split)
        cache.parent.mkdir(parents=True, exist_ok=True)
        json.dump({str(k): {kk: vv.tolist() for kk, vv in v.items()}
                   for k, v in raw.items()}, open(cache, 'w'))
        print(f'\nCached scores to {cache}')

    configs = {}
    for seed, d in raw.items():
        t = d['true']
        fl, flt = d['flat_logits'], d['flat_logits_tta']
        s1, s2, s3 = d['hier_s1'], d['hier_s2'], d['hier_s3']
        s1t, s2t, s3t = d['hier_s1_tta'], d['hier_s2_tta'], d['hier_s3_tta']

        variants = {
            'A_flat':                 flat_pred(fl),
            'A2_flat_tta':            flat_pred(flt),
            'B_hier_no_tta':          hier_tree(s1, s2, s3),
            'B2_hier_tta':            hier_tree(s1t, s2t, s3t),
            # teacher's proposal: flat gate + hierarchical(TTA) subtree
            'C_flatgate_hiersub_tta': compose(flat_gate(fl), hier_subtree(s2t, s3t)),
            'C2_flatgate_tta_hiersub_tta': compose(flat_gate(flt), hier_subtree(s2t, s3t)),
            # reverse: hierarchical(TTA) gate + flat subtree
            'D_hiergate_tta_flatsub': compose(s1t > 0, flat_subtree(fl)),
            'D2_hiergate_tta_flatsub_tta': compose(s1t > 0, flat_subtree(flt)),
            # oracle gate, to bound how much the gate costs each subtree.
            # TTA on both sides so these are directly comparable to B2/D2.
            'E_oraclegate_hiersub_tta': compose(t == 0, hier_subtree(s2t, s3t)),
            'E2_oraclegate_flatsub_tta': compose(t == 0, flat_subtree(flt)),
        }
        for name, pred in variants.items():
            configs.setdefault(name, []).append(score(t, pred))

    print(f'\n{"="*104}')
    print(f'{"config":32s} {"BA mean±std":>16s} {"OA mean±std":>16s}   '
          f'{"Pel":>6s} {"Ooid":>6s} {"Brok":>6s} {"Intra":>6s}')
    print('=' * 104)
    summary = {}
    for name, runs in configs.items():
        ba = np.array([r['ba'] for r in runs])
        oa = np.array([r['oa'] for r in runs])
        rec = np.array([r['recall'] for r in runs])
        print(f'{name:32s} {ba.mean()*100:7.2f}±{ba.std()*100:5.2f}  '
              f'{oa.mean()*100:7.2f}±{oa.std()*100:5.2f}   '
              + ' '.join(f'{v*100:6.1f}' for v in rec.mean(axis=0)))
        summary[name] = {
            'ba_mean': float(ba.mean()), 'ba_std': float(ba.std()),
            'oa_mean': float(oa.mean()), 'oa_std': float(oa.std()),
            'ba_per_seed': ba.tolist(),
            'recall_mean': rec.mean(axis=0).tolist(),
            'recall_std': rec.std(axis=0).tolist(),
        }

    base = np.array(summary['B2_hier_tta']['ba_per_seed'])
    print(f'\nPaired deltas vs B2_hier_tta (per-seed BA):')
    for name in ['A_flat', 'C_flatgate_hiersub_tta', 'C2_flatgate_tta_hiersub_tta',
                 'D_hiergate_tta_flatsub', 'D2_hiergate_tta_flatsub_tta']:
        d = np.array(summary[name]['ba_per_seed']) - base
        wins = int((d > 0).sum())
        print(f'  {name:32s} {d.mean()*100:+6.2f} pp  (wins {wins}/10, '
              f'min {d.min()*100:+.1f}, max {d.max()*100:+.1f})')

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out, 'w'), indent=2)
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_seeds', type=int, default=10)
    p.add_argument('--seed_start', type=int, default=0,
                   help='first seed to score; 10 for the replication set')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'],
                   help='which split to score; use val to choose a config '
                        'without touching test')
    p.add_argument('--cache', default='results/hybrid_gate/raw_scores.json')
    p.add_argument('--output', default='results/hybrid_gate/summary.json')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    main(args)
