"""Whole-grain patch variants (follow-up to E6: peloid->intraclast errors track patch truncation).

The paper patches (data/processed/patches) are fixed 96x96 crops around the centroid with no resizing, so grains
wider than 96 px are cut at the patch border (90% of intraclasts, 13% of peloids). Two alternatives, same grain ids
and file names, so every existing split file works unchanged:

  fit96   square crop of side max(96, margin * longest bbox side) around the bbox centre, resized to 96.
          Grains that fit in 96 px are identical to the paper patch geometry (no rescaling); larger grains are
          shrunk until they fit. No truncation; size is still visible (large grains fill the patch).
  fitall  square crop of side margin * longest bbox side for every grain, resized to 96. Every grain fills the
          patch: no truncation and no size cue (scale-normalised).

Masking as in the paper: pixels outside the annotated polygon are 0. Crops reaching outside the image are
zero-padded. The grain order is rebuilt with the paper loader and checked against grain_metadata.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.labelme_loader import load_all_annotations, load_image_from_labelme, load_labelme_json  # noqa: E402


def crop(image, points, mode, margin, size):
    pts = np.asarray(points, dtype=np.float32)
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    side = margin * max(x1 - x0, y1 - y0)
    if mode == 'fit96':
        side = max(side, size)
    side = int(np.ceil(side))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side, 3), np.uint8)
    h, w = image.shape[:2]
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(w, left + side), min(h, top + side)
    out[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = (image[sy0:sy1, sx0:sx1] *
                                                       mask[sy0:sy1, sx0:sx1, None])
    if side != size:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
    return out, side


def main(args):
    raw = Path(args.raw_dir)
    meta = json.load(open(args.metadata))
    ann = load_all_annotations(raw, filter_classes=True)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gid, info = 0, []
    for name in sorted(ann):
        image = load_image_from_labelme(load_labelme_json(raw / f'{name}.json'), raw)
        for gi, g in enumerate(ann[name]):
            m = meta[gid]
            assert (m['image_name'], m['grain_idx'], m['label'], list(m['centroid'])) == \
                   (name, gi, g['label'], list(g['centroid'])), (gid, m, name, gi)
            patch, side = crop(image, g['points'], args.mode, args.margin, args.size)
            cv2.imwrite(str(out_dir / m['patch_filename']), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
            info.append({'grain_id': gid, 'crop_side_px': side, 'scale': args.size / side})
            gid += 1
    assert gid == len(meta), (gid, len(meta))
    json.dump({'mode': args.mode, 'margin': args.margin, 'size': args.size, 'grains': info},
              open(out_dir / 'crop_info.json', 'w'))
    sides = np.array([i['crop_side_px'] for i in info])
    print(f'{args.mode}: {gid} patches -> {out_dir}; crop side median {np.median(sides):.0f}, '
          f'resized {np.mean(sides != args.size):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['fit96', 'fitall'])
    ap.add_argument('--margin', type=float, default=1.1)
    ap.add_argument('--size', type=int, default=96)
    ap.add_argument('--raw_dir', default='data/raw')
    ap.add_argument('--metadata', default='data/processed/grain_metadata.json')
    ap.add_argument('--out_dir', required=True)
    main(ap.parse_args())
