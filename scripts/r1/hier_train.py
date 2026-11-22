"""E4 (R1.5, oversampling factor) and E5 (R1.7, curriculum ablation) for the hierarchical model.

Training step, loss functions, validation metric and checkpoint rule are imported unchanged from
scripts/exp_combined.py (the paper code). Only the phase schedule and the batch sampler are varied:

  --schedule paper   P1 10 ep frozen backbone, all heads, lr 1e-3
                     P2 15 ep backbone + head 1 (heads 2/3 frozen), lr 1e-4
                     P3 15 ep head 1 frozen, backbone + heads 2/3, lr 1e-4
                     P4 10 ep everything, lr 1e-5                    (= exp_combined.py defaults)
  --schedule noP1 / noP2 / noP3 / noP4   the same with that phase removed (0 epochs; the freeze/unfreeze
                     steps still run, exactly as exp_combined.py does with --phaseN_epochs 0)
  --schedule joint   50 ep, everything trainable, all heads, lr 1e-4 (no curriculum)

  --oversample K     broken-ooid repetition factor inside the StageWiseBatchSampler (paper: 15)
  --fixed_batches N  force N batches per epoch (the sampler otherwise derives the epoch length from K,
                     so K and the amount of training are confounded). 27 = epoch length at K = 15.

Reported: test/val metrics of the best-validation checkpoint and of the final-epoch model, both with and
without TTA; train BA (no augmentation) for both, to show the train-val gap; per-grain head logits.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew                       # noqa: E402
from src.data.samplers import StageWiseBatchSampler                    # noqa: E402
from src.models.focal_loss import FocalLoss                            # noqa: E402
from src.models.hierarchical_model import HierarchicalGrainClassifier  # noqa: E402
from src.utils.reproducibility import set_seed                          # noqa: E402
from exp_combined import evaluate, make_loader, train_epoch            # noqa: E402
from r1.common import get_device, provenance, summarize, write_json    # noqa: E402
from r1.thresholds import head_logits, route                           # noqa: E402

ALL = ['stage1', 'stage2', 'stage3']
PAPER = [  # (name, epochs, active stages, lr, setup)
    ('P1', 10, ALL, 1e-3, 'freeze_backbone'),
    ('P2', 15, ['stage1'], 1e-4, 'backbone_head1'),
    ('P3', 15, ['stage2', 'stage3'], 1e-4, 'heads23'),
    ('P4', 10, ALL, 1e-5, 'all'),
]


def schedule(name):
    if name == 'paper':
        return PAPER
    if name == 'joint':
        return [('J', 50, ALL, 1e-4, 'all')]
    drop = name[2:]                       # noP1 -> P1
    return [(n, 0 if n == drop else e, s, lr, f) for n, e, s, lr, f in PAPER]


def setup(model, kind):
    if kind == 'freeze_backbone':
        model.freeze_backbone()
    elif kind == 'backbone_head1':        # exp_combined.freeze_heads_23
        model.unfreeze_backbone()
        for p in model.head_stage2.parameters(): p.requires_grad = False
        for p in model.head_stage3.parameters(): p.requires_grad = False
    elif kind == 'heads23':               # exp_combined.freeze_head1_unfreeze_23
        for p in model.head_stage1.parameters(): p.requires_grad = False
        for p in model.head_stage2.parameters(): p.requires_grad = True
        for p in model.head_stage3.parameters(): p.requires_grad = True
    elif kind == 'all':
        for p in model.parameters(): p.requires_grad = True


class FixedLengthStageWiseBatchSampler(StageWiseBatchSampler):
    def __init__(self, *a, num_batches, **kw):
        super().__init__(*a, **kw)
        self.num_batches = num_batches


def train_loader(args):
    ds = GrainDatasetNew(split='train', split_dir=args.split_dir)
    if args.fixed_batches:
        bs = FixedLengthStageWiseBatchSampler(ds, batch_size=args.batch_size,
                                              broken_ooid_oversample=args.oversample,
                                              num_batches=args.fixed_batches)
    else:
        bs = StageWiseBatchSampler(ds, batch_size=args.batch_size, broken_ooid_oversample=args.oversample)
    return DataLoader(ds, batch_sampler=bs, num_workers=0)


def evaluate_all(model, sets, device):
    res, logits = {}, {}
    for split, ds in sets.items():
        y, plain, tta = head_logits(model, ds, device)
        res[split] = {'no_tta': summarize(y, route(plain, .5, .5, .5)),
                      'tta': summarize(y, route(tta, .5, .5, .5))}
        logits[split] = (y, plain, tta)
    return res, logits


def main(args):
    set_seed(args.seed)
    device = get_device()
    print(f'schedule={args.schedule} oversample={args.oversample} fixed_batches={args.fixed_batches} '
          f'seed={args.seed} split={args.split_dir} device={device}')
    val_loader = make_loader('val', args.batch_size, args.split_dir)
    train_eval = GrainDatasetNew(split='train', split_dir=args.split_dir)
    val_ds = GrainDatasetNew(split='val', split_dir=args.split_dir)
    train_eval.transform = val_ds.transform                    # train set without augmentation
    sets = {'train': train_eval, 'val': val_ds,
            'test': GrainDatasetNew(split='test', split_dir=args.split_dir)}

    model = HierarchicalGrainClassifier(pretrained=True).to(device)
    loss_fns = {'stage1': FocalLoss(alpha=0.25, gamma=2.0),
                'stage2': FocalLoss(alpha=0.50, gamma=2.0),
                'stage3': FocalLoss(alpha=0.75, gamma=2.0)}
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ba, best_at, history, batches = 0.0, None, [], None
    for name, epochs, stages, lr, kind in schedule(args.schedule):
        setup(model, kind)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=1e-4)
        loader = train_loader(args)
        batches = len(loader)
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, loader, optimizer, loss_fns, device, stages)
            ba = evaluate(model, val_loader, device)
            history.append({'phase': name, 'epoch': epoch, 'loss': loss, 'val_ba': ba})
            print(f'{name} epoch {epoch:2d} loss={loss:.4f} val_ba={ba:.4f}', flush=True)
            if ba > best_ba:
                best_ba, best_at = ba, (name, epoch, len(history))
                torch.save(model.state_dict(), ckpt_dir / 'best_model.pth')

    final, final_logits = evaluate_all(model, sets, device)
    model.load_state_dict(torch.load(ckpt_dir / 'best_model.pth', map_location=device))
    best, best_logits = evaluate_all(model, sets, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.output).with_suffix('.logits.npz'),
                        **{f'{w}_{s}_{k}': v for w, L in (('best', best_logits), ('final', final_logits))
                           for s, (y, p, t) in L.items() if s != 'train'
                           for k, v in (('y', y), ('plain', p), ('tta', t))})
    out = {'provenance': provenance(args, device), 'schedule': args.schedule,
           'phases': [list(p[:4]) for p in schedule(args.schedule)],
           'oversample': args.oversample, 'fixed_batches': args.fixed_batches, 'batches_per_epoch': batches,
           'best_val_ba': best_ba, 'best_phase': best_at[0], 'best_phase_epoch': best_at[1],
           'best_global_epoch': best_at[2], 'total_epochs': len(history),
           'best': best, 'final': final, 'history': history}
    write_json(out, args.output)
    (ckpt_dir / 'best_model.pth').unlink()
    print(f"TEST BA best(tta)={best['test']['tta']['balanced_accuracy']:.4f} "
          f"final(tta)={final['test']['tta']['balanced_accuracy']:.4f} best_at={best_at}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--schedule', default='paper', choices=['paper', 'joint', 'noP1', 'noP2', 'noP3', 'noP4'])
    ap.add_argument('--oversample', type=int, default=15)
    ap.add_argument('--fixed_batches', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--output', required=True)
    main(ap.parse_args())
