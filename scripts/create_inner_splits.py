"""Split each seed's validation set in two, so model selection and configuration
selection use disjoint data.

The hybrid gate study picked its configuration by scoring every candidate on the
test split. Re-picking on `val` does not repair that, because both trainers
already choose the checkpoint by best val BA — validation is fitted, and the
configuration that happens to be the selection metric wins there by ~10 pp.

This produces a clean four-way protocol per seed:

    train    unchanged, model fitting
    val_a    checkpoint selection during training  (was: all of val)
    val_b    configuration selection, never seen during training
    test     unchanged, reported once

train and test are left byte-identical to the existing splits, so numbers stay
comparable to the published runs.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split


def main(args):
    root = Path(args.splits_dir)
    for offset in range(args.num_splits):
        seed = args.seed_start + offset
        d = root / f'seed_{seed:03d}'
        payload = json.load(open(d / 'val_split.json'))
        grains = payload['grains']
        labels = [g['label'] for g in grains]

        # Stratified halves. Broken ooid is the binding constraint: with ~6 in
        # val, each half gets ~3, so this is deliberately the smallest usable
        # selection set rather than a comfortable one.
        a, b = train_test_split(grains, test_size=0.5, random_state=seed,
                                stratify=labels)

        for name, part in (('val_a', a), ('val_b', b)):
            out = {
                'split': name,
                'random_seed': seed,
                'derived_from': 'val_split.json',
                'grains': part,
                'class_distribution': dict(Counter(g['label'] for g in part)),
            }
            json.dump(out, open(d / f'{name}_split.json', 'w'), indent=2)

        print(f'seed {seed:03d}: val {len(grains)} -> val_a {len(a)}, '
              f'val_b {len(b)}')
        for name, part in (('val_a', a), ('val_b', b)):
            dist = Counter(g['label'] for g in part)
            print(f'    {name}: ' + ', '.join(
                f'{k} {v}' for k, v in sorted(dist.items())))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--splits_dir', default='data/repeated_splits')
    p.add_argument('--num_splits', type=int, default=10)
    p.add_argument('--seed_start', type=int, default=0)
    main(p.parse_args())
