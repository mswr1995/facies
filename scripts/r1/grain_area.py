"""Polygon area (px) and longest bbox side for every grain, in grain_metadata order. Output: results/r1/final/grain_geometry.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.labelme_loader import load_all_annotations  # noqa: E402

meta = json.load(open('data/processed/grain_metadata.json'))
ann = load_all_annotations(Path('data/raw'), filter_classes=True)
out, gid = [], 0
for name in sorted(ann):
    for gi, g in enumerate(ann[name]):
        m = meta[gid]; assert (m['image_name'], m['grain_idx']) == (name, gi)
        p = np.asarray(g['points'], float); x, y = p[:, 0], p[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        out.append({'grain_id': gid, 'label': m['label'], 'area_px': float(area),
                    'bbox_long_px': float(max(np.ptp(x), np.ptp(y))), 'image': name})
        gid += 1
assert gid == len(meta)
Path('results/r1/final').mkdir(parents=True, exist_ok=True)
json.dump(out, open('results/r1/final/grain_geometry.json', 'w'))
print(gid, 'grains')
