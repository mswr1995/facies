"""E3f (Reviewer 1.4): SMOTE baseline in feature space.

Pixel-level SMOTE on images produces blended, non-physical grains, so SMOTE is applied to the
512-d backbone features instead:

  1. Train a flat ResNet-18 with plain cross-entropy (identical to variant `ce`).
  2. Extract 512-d features (no augmentation) for train / val / test.
  3. Fit three heads on the SAME frozen backbone, so only the head differs:
       ce_head   : the network's own softmax layer
       lr        : multinomial logistic regression on the original training features
       lr_smote  : the same logistic regression on SMOTE-balanced training features
  4. Evaluate all heads on val and test, with and without TTA (features averaged over 6 views).

SMOTE: imbalanced-learn, k_neighbors=5, all minority classes up-sampled to the peloid count.
No hyper-parameter is tuned on the test set.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew           # noqa: E402
from src.utils.reproducibility import set_seed              # noqa: E402
from flat_baseline import FlatResNet18                      # noqa: E402
from r1.common import (LABEL_MAP, get_device, provenance, summarize,  # noqa: E402
                       tta_views, write_json)
from r1.flat_variants import train_epoch                    # noqa: E402


@torch.no_grad()
def features(model, ds, device):
    """512-d features and the network's own logits, plain and TTA-averaged."""
    model.eval()
    fc = model.model.fc
    trues, f_plain, f_tta, l_plain, l_tta = [], [], [], [], []
    for images, _, meta in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        images = images.to(device)
        model.model.fc = nn.Identity()
        f = model(images)
        fv = model(tta_views(images).flatten(0, 1)).view(6, len(images), -1)
        model.model.fc = fc
        f_plain.append(f.cpu()); f_tta.append(fv.cpu())
        l_plain.append(fc(f).cpu()); l_tta.append(fc(fv).mean(0).cpu())
        trues.extend(LABEL_MAP[l] for l in meta['label'])
    return (np.array(trues), torch.cat(f_plain).numpy(), torch.cat(f_tta, dim=1).numpy(),
            torch.cat(l_plain).numpy(), torch.cat(l_tta).numpy())


def lr_head(seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=5000, random_state=seed))


def main(args):
    set_seed(args.seed)
    device = get_device()
    print(f'smote seed={args.seed} split={args.split_dir} device={device}')

    train_ds = GrainDatasetNew(split='train', split_dir=args.split_dir)
    val_ds = GrainDatasetNew(split='val', split_dir=args.split_dir)
    test_ds = GrainDatasetNew(split='test', split_dir=args.split_dir)
    train_eval_ds = GrainDatasetNew(split='train', split_dir=args.split_dir)
    train_eval_ds.transform = val_ds.transform            # no augmentation for feature extraction

    # Step 1: flat CE training, same settings as flat_variants.py --variant ce
    model = FlatResNet18(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    ckpt = Path(args.output).with_suffix('.tmp_best.pth')
    best_ba, best_epoch = -1.0, None
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, criterion, device)
        y, _, _, lp, _ = features(model, val_ds, device)
        ba = summarize(y, lp.argmax(1))['balanced_accuracy']
        scheduler.step(1 - ba)
        print(f'epoch {epoch:3d} loss={loss:.4f} val_ba={ba:.4f}', flush=True)
        if ba > best_ba:
            best_ba, best_epoch = ba, epoch
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    ckpt.unlink()

    # Step 2: features
    ytr, ftr, _, _, _ = features(model, train_eval_ds, device)
    sets = {s: features(model, ds, device) for s, ds in (('val', val_ds), ('test', test_ds))}

    # Step 3: heads
    lr = lr_head(args.seed).fit(ftr, ytr)
    sm = SMOTE(k_neighbors=5, random_state=args.seed)
    ftr_s, ytr_s = sm.fit_resample(ftr, ytr)
    lr_s = lr_head(args.seed).fit(ftr_s, ytr_s)

    out = {'provenance': provenance(args, device), 'best_val_ba': best_ba, 'best_epoch': best_epoch,
           'train_counts_before_smote': np.bincount(ytr, minlength=4).tolist(),
           'train_counts_after_smote': np.bincount(ytr_s, minlength=4).tolist()}
    for split, (y, fp, ft, lp, lt) in sets.items():
        def tta_pred(head):
            return np.mean([head.decision_function(v) for v in ft], axis=0).argmax(1)
        out[split] = {
            'ce_head':  {'no_tta': summarize(y, lp.argmax(1)), 'tta': summarize(y, lt.argmax(1))},
            'lr':       {'no_tta': summarize(y, lr.predict(fp)), 'tta': summarize(y, tta_pred(lr))},
            'lr_smote': {'no_tta': summarize(y, lr_s.predict(fp)), 'tta': summarize(y, tta_pred(lr_s))},
        }
    write_json(out, args.output)
    t = out['test']
    print('TEST BA (tta): ' + ' '.join(f"{k}={t[k]['tta']['balanced_accuracy']:.4f}" for k in t))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--output', required=True)
    main(ap.parse_args())
