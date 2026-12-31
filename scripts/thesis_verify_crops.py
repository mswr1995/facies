"""Run python3 scripts/thesis_verify_crops.py to audit both crop pipelines and build the thesis table."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import labelme_loader as loader
from scripts.r1.make_patches import crop

DATA = ROOT / 'data'
OUT = ROOT / 'results/thesis/cropping'
TABLE = ROOT / 'Thesis/tablolar/b_kirpma.tex'
LABELS = ['Peloid', 'Ooid', 'Broken ooid', 'Intraclast']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_grains():
    raw, proc = DATA / 'raw', DATA / 'processed'
    meta = read(proc / 'grain_metadata.json')
    annotations = loader.load_all_annotations(raw, filter_classes=True)
    records = []
    for name in sorted(annotations):
        image = loader.load_image_from_labelme(loader.load_labelme_json(raw / f'{name}.json'), raw)
        for index, grain in enumerate(annotations[name]):
            gid = len(records)
            m = meta[gid]
            x, y = grain['centroid']
            require((gid, name, index, grain['label'], [x, y]) ==
                    tuple(m[k] for k in ('grain_id', 'image_name', 'grain_idx', 'label', 'centroid')),
                    f'Metadata mismatch at grain {gid}')
            patch = loader.extract_grain_patch(image, grain, patch_size=96, with_mask=True)
            whole, _ = crop(image, grain['points'], 'fitall', 1.1, 96)
            for directory, rgb in [('patches', patch), ('patches_fitall', whole)]:
                path = proc / directory / m['patch_filename']
                require(np.array_equal(cv2.imread(str(path)), rgb[:, :, ::-1]), f'Image mismatch at {path}')

            # Measure the original mask before resizing or interpolation. Padding adds no grain pixels.
            mask = loader.polygon_to_mask(grain['points'], image.shape[:2])
            area = cv2.countNonZero(mask)
            kept = cv2.countNonZero(mask[max(0, y-48):y+48, max(0, x-48):x+48])
            bx, by, w, h = cv2.boundingRect(mask)
            outside = bx < x-48 or by < y-48 or bx+w > x+48 or by+h > y+48
            require(area > 0 and outside == (kept < area), f'Inconsistent mask at grain {gid}')
            # Edge contact is a separate diagnostic for the historical seed-42 percentages.
            touches = bool(patch[[0, -1]].any() or patch[:, [0, -1]].any())
            records.append(dict(grain_id=gid, image=name, label=m['label'], mask_px=area,
                                retained_px=kept, lost_px=area-kept, lost_fraction=(area-kept)/area,
                                truncated=outside, edge_contact=touches))
    require(len(records) == len(meta) == 2642, 'Incomplete grain set')
    return records


def predictions(path, expected):
    with np.load(path) as data:
        ids, y, logits = (data[key] for key in ('grain_ids', 'y', 'logits_tta'))
    require(len(ids) == len(expected) and dict(zip(ids, y)) == expected, f'Split mismatch in {path}')
    require(logits.shape == (len(ids), 3) and np.isfinite(logits).all(), f'Invalid logits in {path}')
    a, b, c = logits.T
    pred = np.where(a > 0, 0, np.where(b <= 0, 3, np.where(c > 0, 1, 2)))
    return {int(i): LABELS[v] for i, v in zip(ids, pred)}


def paired_ooids(records):
    pairs = []
    for seed in range(10):
        split = f'seed_{seed:03d}'
        test = read(DATA / 'repeated_splits' / split / 'test_split.json')['grains']
        expected = {g['grain_id']: LABELS.index(g['label']) for g in test}
        require(len(expected) == len(test) == 529 and list(expected.values()).count(1) == 42,
                f'Unexpected counts in {split}')
        runs = ROOT / 'results/r1'
        old = predictions(runs / 'e3' / split / 'hier_wce.test_logits.npz', expected)
        new = predictions(runs / 'e8' / split / 'hier_wce_fitall.test_logits.npz', expected)
        for gid, label in expected.items():
            require(records[gid]['label'] == LABELS[label], f'Label mismatch at {gid}')
            if LABELS[label] == 'Ooid':
                pairs.append(dict(split=split, grain_id=gid, truncated=records[gid]['truncated'],
                                  centroid=old[gid], whole_grain=new[gid]))
    return pairs


def summarize(grains, pairs):
    seed42 = read(DATA / 'processed/test_split.json')['grains']
    ids = {g['grain_id'] for g in seed42}
    require(len(ids) == len(seed42) == 529, 'Invalid seed-42 split')
    stats = {}
    for label in LABELS:
        group = [g for g in grains if g['label'] == label]
        test = [g for g in group if g['grain_id'] in ids]
        lost = sum(g['truncated'] for g in group)
        stats[label] = dict(total=len(group), truncated=lost, percent=100*lost/len(group),
                            seed42_total=len(test), seed42_edge_contact=sum(g['edge_contact'] for g in test),
                            seed42_truncated=sum(g['truncated'] for g in test),
                            lost_at_least_pct={str(t): sum(100*g['lost_px'] >= t*g['mask_px'] for g in group)
                                               for t in (1, 5, 10)})
    groups = {}
    for cut, key in [(False, 'contained'), (True, 'truncated')]:
        group = [p for p in pairs if p['truncated'] == cut]
        n = len(group)
        old, new = (sum(p[k] == 'Ooid' for p in group) for k in ('centroid', 'whole_grain'))
        fixed = [p for p in group if p['centroid'] != 'Ooid' and p['whole_grain'] == 'Ooid']
        groups[key] = dict(pairs=n, distinct_grains=len({p['grain_id'] for p in group}),
                           centroid_correct=old, whole_correct=new, corrected=len(fixed),
                           newly_wrong=sum(p['centroid'] == 'Ooid' and p['whole_grain'] != 'Ooid' for p in group),
                           previous_labels=dict(Counter(p['centroid'] for p in fixed)),
                           centroid_recall=100*old/n, whole_recall=100*new/n, delta_pp=100*(new-old)/n)
    return dict(pixel_identical_patches_per_method=len(grains), classes=stats,
                development_ooids=groups, distinct_ooids=len({p['grain_id'] for p in pairs}))


def write_table(summary):
    lines = [r'% scripts/thesis_verify_crops.py',
             r'\begin{table}[!ht]', r'\centering',
             r'\caption[Sağlam ooidlerin sabit pencereye sığma durumuna göre sınıflandırma başarımı]{'
             r'Hiyerarşik modelin sağlam ooidleri doğru tanıma oranı. Her tahmin çifti aynı veri ayrımında '
             r'aynı tanenin iki farklı yöntemle hazırlanan görüntülerine aittir. Fark, yuvarlanmamış '
             r'oranlar üzerinden yüzde puan cinsinden hesaplanmıştır}',
             r'\label{tab:b_kirpma}', r'\small', r'\begin{tabular}{lrrrr}', r'\toprule',
             r'& Tahmin & \multicolumn{2}{c}{Recall (\%)} & \\', r'\cmidrule(lr){3-4}',
             r'Sabit penceredeki görünüm & çifti sayısı & Centroid & Whole-grain & Fark \\', r'\midrule']
    for key, label in [('contained', 'Tanenin tamamı'), ('truncated', 'Tanenin bir bölümü')]:
        g = summary['development_ooids'][key]
        numbers = f"{g['centroid_recall']:.1f} & {g['whole_recall']:.1f} & {g['delta_pp']:+.1f}"
        lines.append(f"{label} & {g['pairs']} & " + numbers.replace('.', ',') + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    TABLE.write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    grains = verify_grains()
    pairs = paired_ooids(grains)
    summary = summarize(grains, pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [('grains', grains), ('development_ooids', pairs)]:
        with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    write_table(summary)
    print(f'Verified {len(grains)} pairs of saved images and {len(pairs)} prediction pairs.')
