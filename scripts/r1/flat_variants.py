"""E3 (Reviewer 1.4): imbalance-aware flat ResNet-18 baselines.

Variants (all share backbone, input, augmentation, optimiser, epochs, val-BA selection):
  ce        : cross-entropy, uniform shuffling            (= published flat baseline)
  wce       : class-weighted cross-entropy, w_c = N / (K * n_c) from the training split
  focal     : multi-class Focal Loss, gamma = 2, no alpha
  ce_os     : cross-entropy + the hierarchical model's StageWiseBatchSampler (15x)
  focal_os  : Focal Loss + StageWiseBatchSampler (15x)   ("everything except the hierarchy")

Every run is evaluated on val and test, with and without TTA (6 orientations, logits averaged),
and per-grain logits are saved so thresholds/metrics can be recomputed without retraining.

Model, label mapping, optimiser and scheduler are taken from scripts/flat_baseline.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew           # noqa: E402
from src.data.samplers import StageWiseBatchSampler         # noqa: E402
from src.utils.reproducibility import set_seed              # noqa: E402
from flat_baseline import FlatResNet18                      # noqa: E402
from r1.common import (CLASS_NAMES, LABEL_MAP, flat_targets_from_stage_labels,  # noqa: E402
                       get_device, provenance, summarize, tta_views, write_json)

VARIANTS = {
    'ce':       dict(loss='ce',    sampler='shuffle'),
    'wce':      dict(loss='wce',   sampler='shuffle'),
    'focal':    dict(loss='focal', sampler='shuffle'),
    'ce_os':    dict(loss='ce',    sampler='stagewise'),
    'focal_os': dict(loss='focal', sampler='stagewise'),
}


class MultiClassFocalLoss(nn.Module):
    """FL = -(1 - p_t)^gamma * log(p_t), averaged over the batch (Lin et al., 2017)."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, targets[:, None]).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def class_weights(dataset):
    counts = np.zeros(4)
    for s in dataset.samples:
        counts[LABEL_MAP[s['label']]] += 1
    w = counts.sum() / (4 * counts)
    return torch.tensor(w, dtype=torch.float32), counts.tolist()


def make_train_loader(ds, batch_size, sampler, oversample):
    if sampler == 'stagewise':
        bs = StageWiseBatchSampler(ds, batch_size=batch_size, broken_ooid_oversample=oversample)
        return DataLoader(ds, batch_sampler=bs, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for images, labels, _ in loader:
        images = images.to(device)
        targets = flat_targets_from_stage_labels(labels).to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def predict(model, ds, device, batch_size=64):
    """Return true labels, plain logits and TTA-averaged logits for every grain in ds."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    trues, plain, tta = [], [], []
    for images, _, meta in loader:
        images = images.to(device)
        plain.append(model(images).cpu())
        views = tta_views(images)                                   # (6, B, C, H, W)
        v_logits = model(views.flatten(0, 1)).view(6, len(images), -1)
        tta.append(v_logits.mean(0).cpu())
        trues.extend(LABEL_MAP[l] for l in meta['label'])
    return np.array(trues), torch.cat(plain).numpy(), torch.cat(tta).numpy()


def main(args):
    cfg = VARIANTS[args.variant]
    set_seed(args.seed)
    device = get_device()
    print(f'variant={args.variant} {cfg} seed={args.seed} split={args.split_dir} device={device}')

    train_ds = GrainDatasetNew(split='train', split_dir=args.split_dir, patches_dir=args.patches_dir)
    val_ds = GrainDatasetNew(split='val', split_dir=args.split_dir, patches_dir=args.patches_dir)
    test_ds = GrainDatasetNew(split='test', split_dir=args.split_dir, patches_dir=args.patches_dir)
    train_loader = make_train_loader(train_ds, args.batch_size, cfg['sampler'], args.oversample)

    weights, train_counts = class_weights(train_ds)
    if cfg['loss'] == 'ce':
        criterion = nn.CrossEntropyLoss()
    elif cfg['loss'] == 'wce':
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        criterion = MultiClassFocalLoss(gamma=args.gamma)

    # Same model / optimiser / scheduler / epochs / selection rule as scripts/flat_baseline.py
    model = FlatResNet18(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ba, best_epoch, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        y, p, _ = predict(model, val_ds, device)
        ba = summarize(y, p.argmax(1))['balanced_accuracy']
        scheduler.step(1 - ba)
        history.append({'epoch': epoch, 'loss': loss, 'val_ba': ba})
        print(f'epoch {epoch:3d} loss={loss:.4f} val_ba={ba:.4f}', flush=True)
        if ba > best_ba:
            best_ba, best_epoch = ba, epoch
            torch.save(model.state_dict(), ckpt_dir / 'best_model.pth')

    model.load_state_dict(torch.load(ckpt_dir / 'best_model.pth', map_location=device))
    out = {'provenance': provenance(args, device), 'variant': args.variant, 'config': cfg,
           'train_class_counts': dict(zip(CLASS_NAMES, train_counts)),
           'class_weights': dict(zip(CLASS_NAMES, weights.tolist())) if cfg['loss'] == 'wce' else None,
           'best_val_ba': best_ba, 'best_epoch': best_epoch,
           'batches_per_epoch': len(train_loader), 'history': history}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for split, ds in (('val', val_ds), ('test', test_ds)):
        y, plain, tta = predict(model, ds, device)
        out[split] = {'no_tta': summarize(y, plain.argmax(1)), 'tta': summarize(y, tta.argmax(1))}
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
    ap.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--patches_dir', default='data/processed/patches')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--oversample', type=int, default=15)
    ap.add_argument('--gamma', type=float, default=2.0)
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--keep_checkpoint', action='store_true')
    main(ap.parse_args())
