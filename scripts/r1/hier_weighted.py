"""E3h (follow-up to E3): hierarchical architecture trained exactly like the flat weighted-CE baseline.

Question: is the flat_wce > hierarchical gap caused by the architecture or by the training recipe?
This run keeps the hierarchical model (shared ResNet-18 + 3 binary heads, routing at 0.5) and copies
everything else from scripts/r1/flat_variants.py --variant wce:

  * uniform shuffling (no StageWiseBatchSampler), no curriculum: all heads + backbone trained jointly
  * AdamW lr 1e-4, wd 1e-4, ReduceLROnPlateau(patience 5, factor 0.5), 50 epochs, batch 32
  * checkpoint = best validation BA (no TTA)
  * loss: per head, weighted binary cross-entropy over the grains that reach that head; each grain is
    weighted by its flat class weight w_c = N / (K * n_c) (same weights as flat_wce), and the loss is the
    weighted mean (sum w*l / sum w), as in nn.CrossEntropyLoss(weight=...).

Evaluation: val and test, plain and TTA (6 views, head logits averaged), per-grain logits saved.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew                       # noqa: E402
from src.models.hierarchical_model import HierarchicalGrainClassifier  # noqa: E402
from src.utils.reproducibility import set_seed                          # noqa: E402
from r1.common import (CLASS_NAMES, flat_targets_from_stage_labels,    # noqa: E402
                       get_device, provenance, summarize, write_json)
from r1.flat_variants import class_weights                             # noqa: E402
from r1.thresholds import head_logits, route                           # noqa: E402

STAGES = ('stage1', 'stage2', 'stage3')


def weighted_bce(logit, target, w):
    l = F.binary_cross_entropy_with_logits(logit.view(-1), target.float(), reduction='none')
    return (w * l).sum() / w.sum()


def train_epoch(model, loader, optimizer, weights, device):
    model.train()
    total = 0.0
    for images, labels, _ in loader:
        images = images.to(device)
        w = weights[flat_targets_from_stage_labels(labels).to(device)]
        labels = {k: v.to(device) for k, v in labels.items()}
        out = model(images)
        loss = weighted_bce(out['stage1'], labels['stage1'], w)
        for s in ('stage2', 'stage3'):
            m = labels[s] != -1
            if m.any():
                loss = loss + weighted_bce(out[s].view(-1)[m], labels[s][m], w[m])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main(args):
    set_seed(args.seed)
    device = get_device()
    print(f'hier_wce seed={args.seed} split={args.split_dir} device={device}')
    train_ds = GrainDatasetNew(split='train', split_dir=args.split_dir, patches_dir=args.patches_dir)
    val_ds = GrainDatasetNew(split='val', split_dir=args.split_dir, patches_dir=args.patches_dir)
    test_ds = GrainDatasetNew(split='test', split_dir=args.split_dir, patches_dir=args.patches_dir)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    weights, counts = class_weights(train_ds)
    weights = weights.to(device)

    model = HierarchicalGrainClassifier(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ba, best_epoch, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, weights, device)
        y, plain, _ = head_logits(model, val_ds, device)
        ba = summarize(y, route(plain, .5, .5, .5))['balanced_accuracy']
        scheduler.step(1 - ba)
        history.append({'epoch': epoch, 'loss': loss, 'val_ba': ba})
        print(f'epoch {epoch:3d} loss={loss:.4f} val_ba={ba:.4f}', flush=True)
        if ba > best_ba:
            best_ba, best_epoch = ba, epoch
            torch.save(model.state_dict(), ckpt_dir / 'best_model.pth')

    model.load_state_dict(torch.load(ckpt_dir / 'best_model.pth', map_location=device))
    out = {'provenance': provenance(args, device), 'variant': 'hier_wce',
           'class_weights': dict(zip(CLASS_NAMES, weights.tolist())),
           'train_class_counts': dict(zip(CLASS_NAMES, counts)),
           'best_val_ba': best_ba, 'best_epoch': best_epoch,
           'batches_per_epoch': len(loader), 'history': history}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for split, ds in (('val', val_ds), ('test', test_ds)):
        y, plain, tta = head_logits(model, ds, device)
        out[split] = {'no_tta': summarize(y, route(plain, .5, .5, .5)),
                      'tta': summarize(y, route(tta, .5, .5, .5))}
        np.savez_compressed(Path(args.output).with_suffix(f'.{split}_logits.npz'),
                            y=y, logits=plain, logits_tta=tta,
                            grain_ids=np.array([s['grain_id'] for s in ds.samples]))
    write_json(out, args.output)
    if not args.keep_checkpoint:
        (ckpt_dir / 'best_model.pth').unlink()
    t = out['test']
    print(f"TEST BA no_tta={t['no_tta']['balanced_accuracy']:.4f} tta={t['tta']['balanced_accuracy']:.4f} "
          f"best_epoch={best_epoch}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--patches_dir', default='data/processed/patches')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--keep_checkpoint', action='store_true')
    main(ap.parse_args())
