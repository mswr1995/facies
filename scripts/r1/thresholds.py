"""E2 (Reviewer 1.3): validation-selected routing thresholds for the hierarchical model.

Protocol (fixed before looking at any test result):
  * Per-grain head logits are computed for val and test, plain and with TTA (6 views, logits averaged,
    exactly as in scripts/exp_combined.py).
  * Routing: Peloid if p1 > t1; else Intraclast if p2 <= t2; else Ooid if p3 > t3; else Broken ooid.
    With t = (0.5, 0.5, 0.5) this is identical to HierarchicalGrainClassifier.get_predictions.
  * Grid: t1, t2, t3 in {0.05, 0.10, ..., 0.95} (19^3 combinations).
  * Objective: validation balanced accuracy (TTA logits). Ties broken by smallest L1 distance to
    (0.5, 0.5, 0.5), i.e. prefer the default when the validation set cannot tell settings apart.
  * The test set is evaluated once, with the default and with the selected thresholds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_new import GrainDatasetNew                  # noqa: E402
from src.models.hierarchical_model import HierarchicalGrainClassifier  # noqa: E402
from r1.common import LABEL_MAP, get_device, provenance, summarize, tta_views, write_json  # noqa: E402

STAGES = ('stage1', 'stage2', 'stage3')
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


@torch.no_grad()
def head_logits(model, ds, device):
    model.eval()
    trues, plain, tta = [], [], []
    for images, _, meta in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        images = images.to(device)
        out = model(images)
        plain.append(torch.cat([out[s].view(-1, 1) for s in STAGES], 1).cpu())
        views = tta_views(images)
        vo = model(views.flatten(0, 1))
        tta.append(torch.cat([vo[s].view(6, len(images)).mean(0).view(-1, 1) for s in STAGES], 1).cpu())
        trues.extend(LABEL_MAP[l] for l in meta['label'])
    return np.array(trues), torch.cat(plain).numpy(), torch.cat(tta).numpy()


def route(logits, t1, t2, t3):
    p = 1 / (1 + np.exp(-logits))
    pred = np.where(p[:, 2] > t3, 1, 2)          # ooid-like: Ooid or Broken ooid
    pred = np.where(p[:, 1] <= t2, 3, pred)      # non-peloid: Intraclast
    pred = np.where(p[:, 0] > t1, 0, pred)       # Peloid
    return pred


def select(y, logits):
    best = None
    for t1 in GRID:
        for t2 in GRID:
            for t3 in GRID:
                ba = summarize(y, route(logits, t1, t2, t3))['balanced_accuracy']
                key = (round(ba, 10), -(abs(t1 - .5) + abs(t2 - .5) + abs(t3 - .5)))
                if best is None or key > best[0]:
                    best = (key, (float(t1), float(t2), float(t3)), ba)
    return best[1], best[2]


def main(args):
    device = get_device()
    model = HierarchicalGrainClassifier(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    val_ds = GrainDatasetNew(split='val', split_dir=args.split_dir)
    test_ds = GrainDatasetNew(split='test', split_dir=args.split_dir)
    yv, vplain, vtta = head_logits(model, val_ds, device)
    yt, tplain, ttta = head_logits(model, test_ds, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.output).with_suffix('.logits.npz'),
                        y_val=yv, val=vplain, val_tta=vtta, y_test=yt, test=tplain, test_tta=ttta)

    out = {'provenance': provenance(args, device), 'checkpoint': args.checkpoint,
           'grid': GRID.tolist(), 'objective': 'val balanced accuracy (TTA), tie -> closest to 0.5'}
    for name, vl, tl in (('tta', vtta, ttta), ('no_tta', vplain, tplain)):
        t_sel, val_ba = select(yv, vl)
        out[name] = {
            'selected_thresholds': t_sel,
            'val_ba_selected': val_ba,
            'val_default': summarize(yv, route(vl, .5, .5, .5)),
            'test_default': summarize(yt, route(tl, .5, .5, .5)),
            'test_selected': summarize(yt, route(tl, *t_sel)),
        }
    write_json(out, args.output)
    r = out['tta']
    print(f"TTA: selected={r['selected_thresholds']} val_ba {r['val_default']['balanced_accuracy']:.4f}"
          f"->{r['val_ba_selected']:.4f} | test_ba {r['test_default']['balanced_accuracy']:.4f}"
          f"->{r['test_selected']['balanced_accuracy']:.4f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--split_dir', default='data/processed')
    ap.add_argument('--output', required=True)
    main(ap.parse_args())
