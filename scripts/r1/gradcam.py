"""E6 (Reviewer 1.8): Grad-CAM for the hierarchical model on correct and misclassified test grains.

Model: the paper reference checkpoint (checkpoints/exp_combined/best_model.pth), seed-42 split.
Predictions use TTA exactly as in the paper (6 views, head logits averaged, thresholds 0.5).
Grad-CAM (Selvaraju et al., 2017) is computed on the un-augmented view, per head, at ResNet-18
layer3 (6x6 grid for a 96 px input) and layer4 (3x3 grid), upsampled bilinearly to 96x96.

Target score = the logit in the direction of the decision the head took for that grain
(Stage 1: +s1 if predicted peloid else -s1; Stage 2: -s2 if predicted intraclast else +s2;
Stage 3: +s3 if predicted intact ooid else -s3). Stage 2/3 maps are computed for every grain,
also for grains the cascade never routed there.

Per grain we report: true/predicted class, head probabilities, grain area (pixels inside the mask;
patches are masked, background = 0), and for each head/layer the share of CAM mass inside the grain
mask (vs. background / outline).

Figure: rows = correct peloid, correct intraclast, peloid->intraclast (the first four, same grains
as the paper's misclassification figure), intraclast->peloid (all three); each example shows the
patch and the layer3 Grad-CAM of the head that made the deciding call.
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew                       # noqa: E402
from src.models.hierarchical_model import HierarchicalGrainClassifier  # noqa: E402
from r1.common import CLASS_NAMES, LABEL_MAP, get_device, provenance, write_json  # noqa: E402
from r1.thresholds import head_logits, route                           # noqa: E402

STAGES = ('stage1', 'stage2', 'stage3')
LAYERS = {'layer3': 6, 'layer4': 7}          # index in model.backbone (Sequential of ResNet children)


def gradcam(model, images, decisions):
    """images (B,3,H,W); decisions (B,3) in {+1,-1}. Returns {layer: {stage: (B,H,W)}}."""
    acts = {}
    hooks = [model.backbone[i].register_forward_hook(lambda m, inp, out, n=n: acts.__setitem__(n, out))
             for n, i in LAYERS.items()]
    out = model(images)
    for h in hooks:
        h.remove()
    cams = {n: {} for n in LAYERS}
    for k, s in enumerate(STAGES):
        score = (out[s].view(-1) * decisions[:, k]).sum()
        grads = torch.autograd.grad(score, [acts[n] for n in LAYERS], retain_graph=True)
        for (n, a), g in zip(acts.items(), grads):
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=images.shape[-2:], mode='bilinear', align_corners=False)
            cams[n][s] = cam[:, 0].detach().cpu().numpy()
    return cams


def main(args):
    device = get_device()
    model = HierarchicalGrainClassifier(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    ds = GrainDatasetNew(split='test', split_dir=args.split_dir, patches_dir=args.patches_dir)
    y, _, tta = head_logits(model, ds, device)
    pred = route(tta, .5, .5, .5)
    p = 1 / (1 + np.exp(-tta))
    dec = np.stack([np.where(pred == 0, 1, -1),
                    np.where(pred == 3, -1, 1),
                    np.where(pred == 1, 1, -1)], 1).astype(np.float32)

    raw = [cv2.cvtColor(cv2.imread(str(ds.patches_dir / s['patch_filename'])), cv2.COLOR_BGR2RGB)
           for s in ds.samples]
    masks = np.stack([(r.sum(2) > 0) for r in raw])
    cams = {n: {s: [] for s in STAGES} for n in LAYERS}
    for i in range(0, len(ds), 64):
        idx = range(i, min(i + 64, len(ds)))
        imgs = torch.stack([ds[j][0] for j in idx]).to(device)
        c = gradcam(model, imgs, torch.tensor(dec[list(idx)], device=device))
        for n in LAYERS:
            for s in STAGES:
                cams[n][s].append(c[n][s])
    cams = {n: {s: np.concatenate(v) for s, v in d.items()} for n, d in cams.items()}

    def in_mask(c):
        tot = c.sum((1, 2))
        return np.where(tot > 0, (c * masks).sum((1, 2)) / np.maximum(tot, 1e-12), np.nan)

    grains = []
    share = {n: {s: in_mask(cams[n][s]) for s in STAGES} for n in LAYERS}
    for j, smp in enumerate(ds.samples):
        grains.append({'grain_id': smp['grain_id'], 'patch': smp['patch_filename'],
                       'true': CLASS_NAMES[y[j]], 'pred': CLASS_NAMES[pred[j]],
                       'p': p[j].round(4).tolist(), 'area_px': int(masks[j].sum()),
                       'cam_in_mask': {n: {s: float(share[n][s][j]) for s in STAGES} for n in LAYERS}})

    groups = {'correct_peloid': (y == 0) & (pred == 0), 'correct_intraclast': (y == 3) & (pred == 3),
              'peloid_as_intraclast': (y == 0) & (pred == 3), 'intraclast_as_peloid': (y == 3) & (pred == 0),
              'correct_ooid': (y == 1) & (pred == 1), 'correct_broken': (y == 2) & (pred == 2)}
    area = masks.sum((1, 2))
    summary = {}
    for g, m in groups.items():
        summary[g] = {'n': int(m.sum()),
                      'area_px_median': float(np.median(area[m])) if m.any() else None,
                      'area_px_iqr': np.percentile(area[m], [25, 75]).tolist() if m.any() else None,
                      'cam_in_mask_mean': {n: {s: float(np.nanmean(share[n][s][m])) for s in STAGES}
                                           for n in LAYERS} if m.any() else None,
                      'mask_fraction_of_patch_median': float(np.median(area[m] / 96 ** 2)) if m.any() else None}
    write_json({'provenance': provenance(args, device), 'checkpoint': args.checkpoint,
                'confusion_check': {g: v['n'] for g, v in summary.items()},
                'summary': summary, 'grains': grains}, args.output)

    # ---------- figure ----------
    rng = np.random.default_rng(0)
    pick = lambda m, k, rand: (rng.choice(np.flatnonzero(m), k, replace=False) if rand
                               else np.flatnonzero(m)[:k])
    rows = [('Peloid, correct', pick(groups['correct_peloid'], 4, True)),
            ('Intraclast, correct', pick(groups['correct_intraclast'], 4, True)),
            ('Peloid → Intraclast', pick(groups['peloid_as_intraclast'], 4, False)),
            ('Intraclast → Peloid', pick(groups['intraclast_as_peloid'], 4, False))]
    fig, axes = plt.subplots(4, 8, figsize=(13, 7.2))
    for r, (title, idx) in enumerate(rows):
        for k in range(4):
            a_img, a_cam = axes[r, 2 * k], axes[r, 2 * k + 1]
            for a in (a_img, a_cam):
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values(): sp.set_visible(False)
            if k >= len(idx):
                continue
            j = idx[k]
            head = 'stage1' if pred[j] == 0 else 'stage2'
            c = cams['layer3'][head][j]
            c = c / c.max() if c.max() > 0 else c
            a_img.imshow(raw[j])
            a_cam.imshow(raw[j])
            a_cam.imshow(c, cmap='jet', alpha=0.45, vmin=0, vmax=1)
            a_cam.contour(masks[j], levels=[0.5], colors='white', linewidths=0.6)
            a_cam.set_title(f"{'S1' if head == 'stage1' else 'S2'}  in-grain {share['layer3'][head][j]:.0%}",
                            fontsize=7)
            if k == 0:
                a_img.set_ylabel(title, fontsize=9)
    fig.tight_layout()
    out = Path(args.figure)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix('.png'), dpi=200)
    print('groups:', {g: v['n'] for g, v in summary.items()})
    for g, v in summary.items():
        if v['n']:
            print(f"{g:22s} n={v['n']:3d} area_med={v['area_px_median']:.0f} "
                  f"in-mask L3 S1={v['cam_in_mask_mean']['layer3']['stage1']:.2f} "
                  f"S2={v['cam_in_mask_mean']['layer3']['stage2']:.2f} "
                  f"L4 S1={v['cam_in_mask_mean']['layer4']['stage1']:.2f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/exp_combined/best_model.pth')
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--patches_dir', default='data/processed/patches')
    ap.add_argument('--output', default='results/r1/e6/gradcam_reference.json')
    ap.add_argument('--figure', default='results/r1/e6/fig_gradcam.pdf')
    main(ap.parse_args())
