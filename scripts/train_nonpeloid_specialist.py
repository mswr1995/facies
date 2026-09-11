"""
Train a dedicated 3-class non-peloid specialist (Ooid / Broken ooid / Intraclast)
for each repeated split, then compose it with the hierarchical stage-1 gate.

Trained only on true non-peloid grains (~205 per split). Two imbalance strategies
are trained per seed; the one used for the headline number is picked per seed by
validation BA, never by test.

Outputs:
  checkpoints/nonpeloid_specialist/seed_XXX/{balanced,weighted}.pth
  results/hybrid_gate/specialist_scores.json   per-grain test probabilities
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import models
from sklearn.metrics import balanced_accuracy_score

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset_new import GrainDatasetNew
from src.utils.reproducibility import set_seed

# specialist-local label space
SUB_CLASSES = ['Ooid', 'Broken ooid', 'Intraclast']
SUB_MAP = {n: i for i, n in enumerate(SUB_CLASSES)}
# specialist index -> global 4-class index
SUB_TO_GLOBAL = np.array([1, 2, 3])


class NonPeloidResNet18(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = models.resnet18(pretrained=pretrained)
        m.fc = nn.Linear(m.fc.in_features, 3)
        self.model = m

    def forward(self, x):
        return self.model(x)


def tta_batch(image):
    return torch.stack([
        image,
        torch.flip(image, dims=[2]),
        torch.flip(image, dims=[1]),
        torch.rot90(image, k=1, dims=[1, 2]),
        torch.rot90(image, k=2, dims=[1, 2]),
        torch.rot90(image, k=3, dims=[1, 2]),
    ])


def nonpeloid_subset(ds):
    """Indices of non-peloid grains, plus their specialist labels."""
    idx = [i for i, s in enumerate(ds.samples) if s['label'] != 'Peloid']
    labels = np.array([SUB_MAP[ds.samples[i]['label']] for i in idx])
    return idx, labels


def train_one(ds_train, idx_tr, y_tr, ds_val, idx_val, y_val,
              strategy, device, epochs, batch_size, ckpt_path):
    sub_tr = Subset(ds_train, idx_tr)
    counts = np.bincount(y_tr, minlength=3).astype(float)

    if strategy == 'balanced':
        # inverse-frequency resampling, uniform CE
        w = (1.0 / counts)[y_tr]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(y_tr), replacement=True)
        loader = DataLoader(sub_tr, batch_size=batch_size, sampler=sampler, num_workers=0)
        criterion = nn.CrossEntropyLoss()
    else:  # 'weighted': natural sampling, inverse-frequency loss weights
        loader = DataLoader(sub_tr, batch_size=batch_size, shuffle=True, num_workers=0)
        cw = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float, device=device)
        criterion = nn.CrossEntropyLoss(weight=cw)

    val_loader = DataLoader(Subset(ds_val, idx_val), batch_size=batch_size,
                            shuffle=False, num_workers=0)

    model = NonPeloidResNet18(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    label_lookup = {i: SUB_MAP[ds_train.samples[i]['label']] for i in idx_tr}
    order_tr = list(idx_tr)

    best_ba, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for images, _, metadata in loader:
            images = images.to(device)
            targets = torch.tensor([SUB_MAP[l] for l in metadata['label']],
                                   device=device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for images, _, _ in val_loader:
                preds.extend(model(images.to(device)).argmax(1).cpu().tolist())
        ba = balanced_accuracy_score(y_val, preds)
        scheduler.step(1 - ba)
        if ba > best_ba:
            best_ba = ba
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)
    return model, best_ba


def dump_test_probs(model, ds_test, device):
    """Specialist probabilities for EVERY test grain (gate may route peloids in)."""
    model.eval()
    plain, tta = [], []
    with torch.no_grad():
        for i in range(len(ds_test)):
            image, _, _ = ds_test[i]
            plain.append(torch.softmax(model(image.unsqueeze(0).to(device)), 1)[0].cpu().tolist())
            tta.append(torch.softmax(model(tta_batch(image).to(device)), 1).mean(0).cpu().tolist())
    return plain, tta


def main(args):
    device = 'mps' if torch.backends.mps.is_available() else (
        'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    out = {}
    for seed in range(args.num_seeds):
        set_seed(seed)
        split_dir = f'data/repeated_splits/seed_{seed:03d}'
        ds_train = GrainDatasetNew(split='train', split_dir=split_dir)
        ds_val = GrainDatasetNew(split='val', split_dir=split_dir)
        ds_test = GrainDatasetNew(split='test', split_dir=split_dir)

        idx_tr, y_tr = nonpeloid_subset(ds_train)
        idx_val, y_val = nonpeloid_subset(ds_val)
        print(f'\n=== seed {seed}: {len(idx_tr)} train / {len(idx_val)} val non-peloid grains ===')

        seed_out = {}
        for strategy in ['balanced', 'weighted']:
            ckpt = Path(f'checkpoints/nonpeloid_specialist/seed_{seed:03d}/{strategy}.pth')
            model, val_ba = train_one(ds_train, idx_tr, y_tr, ds_val, idx_val, y_val,
                                      strategy, device, args.epochs, args.batch_size, ckpt)
            plain, tta = dump_test_probs(model, ds_test, device)
            seed_out[strategy] = {'val_ba': val_ba, 'probs': plain, 'probs_tta': tta}
            print(f'  {strategy:9s} val 3-class BA = {val_ba:.4f}')
        out[str(seed)] = seed_out

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, 'w'))
    print(f'\nSaved specialist scores to {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_seeds', type=int, default=10)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--output', default='results/hybrid_gate/specialist_scores.json')
    args = p.parse_args()
    main(args)
