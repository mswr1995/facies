"""Shared helpers for IEEE Access R1 revision experiments.

Provenance recording, device selection, flat-label mapping, TTA, metrics.
Nothing here changes model or training logic of the published code.
"""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def provenance(args, device):
    """Record exactly which code, data and environment produced a result."""
    def git(*cmd):
        try:
            return subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()
        except Exception:
            return None
    return {
        'git_commit': git('rev-parse', 'HEAD'),
        'git_dirty': bool(git('status', '--porcelain', '--', 'scripts', 'src')),
        'command': ' '.join([sys.executable, *sys.argv]),
        'args': vars(args),
        'device': device,
        'torch': torch.__version__,
        'python': platform.python_version(),
        'machine': platform.machine(),
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


def flat_targets_from_stage_labels(labels):
    """Same mapping as scripts/flat_baseline.py (published flat baseline).

    stage1=1 -> Peloid(0); stage2=0 -> Intraclast(3); stage3=1 -> Ooid(1); else Broken ooid(2).
    """
    s1, s2, s3 = labels['stage1'], labels['stage2'], labels['stage3']
    t = torch.full((len(s1),), 2, dtype=torch.long)
    t[s3 == 1] = 1
    t[s2 == 0] = 3
    t[s1 == 1] = 0
    return t


def tta_views(images):
    """Six orientations used in the paper (identity, hflip, vflip, rot90/180/270).

    images: (B, C, H, W). Returns (6, B, C, H, W).
    """
    return torch.stack([
        images,
        torch.flip(images, dims=[3]),
        torch.flip(images, dims=[2]),
        torch.rot90(images, k=1, dims=[2, 3]),
        torch.rot90(images, k=2, dims=[2, 3]),
        torch.rot90(images, k=3, dims=[2, 3]),
    ])


def summarize(trues, preds):
    trues, preds = np.asarray(trues), np.asarray(preds)
    cm = confusion_matrix(trues, preds, labels=[0, 1, 2, 3])
    return {
        'balanced_accuracy': float(balanced_accuracy_score(trues, preds)),
        'overall_accuracy': float((trues == preds).mean()),
        'macro_f1': float(f1_score(trues, preds, labels=[0, 1, 2, 3], average='macro', zero_division=0)),
        'confusion_matrix': cm.tolist(),
        'per_class_recall': {CLASS_NAMES[i]: float(cm[i, i] / cm[i].sum()) for i in range(4)},
        'per_class_counts': {CLASS_NAMES[i]: int(cm[i].sum()) for i in range(4)},
    }


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
