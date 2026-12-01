"""Thesis phase B: re-evaluate the surviving single-split checkpoints on the seed-42 test set.

One script, one protocol (CPU, fixed thresholds 0.5 / argmax, with and without 6-view TTA),
so the thesis's exploratory table has one consistent source. Inference only, no training.

    python scripts/thesis_phase_b_eval.py
Output: results/thesis/phase_b_seed42.json
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.flat_baseline import FlatResNet18
from scripts.r1.common import LABEL_MAP, summarize, tta_views, write_json
from src.data.dataset_new import GrainDatasetNew
from src.models.hierarchical_model import HierarchicalGrainClassifier

CHECKPOINTS = {
    'flat_baseline': ('flat', 'checkpoints/flat_baseline/best_model.pth'),
    'improved': ('hier', 'checkpoints/improved/best_model.pth'),
    'exp7_staged': ('hier', 'checkpoints/exp7_staged/best_model.pth'),
    'exp7_fresh': ('hier', 'checkpoints/exp7_fresh/best_model.pth'),
    'exp8_fresh': ('hier', 'checkpoints/exp8_fresh/best_model.pth'),
    'exp_combined': ('hier', 'checkpoints/exp_combined/best_model.pth'),
}


def hier_classes(s1, s2, s3):
    """Hard routing, thresholds 0.5 (same as the papers): peloid, intraclast, ooid, broken ooid."""
    p1, p2, p3 = torch.sigmoid(s1), torch.sigmoid(s2), torch.sigmoid(s3)
    out = torch.where(p3 > 0.5, 1, 2)
    out = torch.where(p2 < 0.5, 3, out)
    return torch.where(p1 > 0.5, 0, out)


def predict(model, kind, images, tta):
    views = tta_views(images) if tta else images.unsqueeze(0)  # (V, B, C, H, W)
    with torch.no_grad():
        outs = [model(v) for v in views]
    if kind == 'flat':
        return torch.stack(outs).mean(0).argmax(1)
    s = {k: torch.stack([o[k].view(-1) for o in outs]).mean(0) for k in ('stage1', 'stage2', 'stage3')}
    return hier_classes(s['stage1'], s['stage2'], s['stage3'])


def main():
    ds = GrainDatasetNew(split='test', split_dir='data/processed')
    images = torch.stack([ds[i][0] for i in range(len(ds))])
    trues = np.array([LABEL_MAP[ds[i][2]['label']] for i in range(len(ds))])
    assert len(trues) == 529, len(trues)

    results = {}
    for name, (kind, path) in CHECKPOINTS.items():
        sd = torch.load(path, map_location='cpu', weights_only=False)
        sd = sd.get('model_state_dict', sd)
        model = FlatResNet18(pretrained=False) if kind == 'flat' else HierarchicalGrainClassifier(pretrained=False)
        model.load_state_dict(sd)
        model.eval()
        results[name] = {'kind': kind, 'checkpoint': path}
        for tta in (False, True):
            preds = torch.cat([predict(model, kind, images[i:i + 64], tta) for i in range(0, len(images), 64)])
            r = summarize(trues, preds.numpy())
            results[name]['tta' if tta else 'no_tta'] = r
            rec = ' '.join(f"{v * 100:5.1f}" for v in r['per_class_recall'].values())
            print(f"{name:14s} tta={tta!s:5s} BA={r['balanced_accuracy'] * 100:5.1f} "
                  f"OA={r['overall_accuracy'] * 100:5.1f} F1={r['macro_f1'] * 100:5.1f} rec[P O B I]={rec}")
    write_json(results, 'results/thesis/phase_b_seed42.json')


if __name__ == '__main__':
    main()
