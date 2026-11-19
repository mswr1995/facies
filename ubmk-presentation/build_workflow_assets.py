"""Render the three workflow panels for the Workflow slide from real project data.

Panel 1: a raw plane-polarised-light micrograph crop.
Panel 2: the same crop with the expert LabelMe polygons drawn in the deck palette.
Panel 3: the masked 96x96 patch of one grain taken from that same crop.

The three panels therefore show one continuous chain rather than three unrelated
images. Provenance is written to workflow-provenance.json.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / 'assets'

IMAGE = 'WT13-ES0023'
CROP = (300, 240, 840, 600)          # x0, y0, x1, y1 — holds all four classes
SCALE = 2                            # render at 2x for projection
# Panel 3 has to make the masking visible, so prefer a grain small enough that a
# clear black surround remains inside the 96x96 window.
TARGET_BLACK_FRACTION = 0.45

# Deck palette, so the overlay matches every other slide.
CLASS_COLORS = {
    'Peloid':      (0x14, 0x2D, 0x43),
    'Ooid':        (0xBC, 0x81, 0x3F),
    'Broken ooid': (0xAC, 0x53, 0x65),
    'Intraclast':  (0x08, 0x7F, 0x8C),
}

x0, y0, x1, y1 = CROP
cw, ch = x1 - x0, y1 - y0

img = Image.open(ROOT / f'data/raw/{IMAGE}.jpg').convert('RGB')
shapes = json.load(open(ROOT / f'data/raw/{IMAGE}.json'))['shapes']

# ── Panel 1: raw crop ────────────────────────────────────────────────────────
raw = img.crop(CROP).resize((cw * SCALE, ch * SCALE), Image.LANCZOS)
raw.save(ASSETS / 'wf_micrograph.png')

# ── Panel 2: expert polygons over the same crop ──────────────────────────────
ann = raw.copy()
fill = Image.new('RGBA', ann.size, (0, 0, 0, 0))
fd = ImageDraw.Draw(fill)
drawn = []
for s in shapes:
    pts = np.asarray(s['points'], dtype=float)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    if not (x0 <= cx < x1 and y0 <= cy < y1):
        continue
    colour = CLASS_COLORS.get(s['label'])
    if colour is None:
        continue
    poly = [((px - x0) * SCALE, (py - y0) * SCALE) for px, py in pts]
    fd.polygon(poly, fill=colour + (95,), outline=colour + (255,), width=3)
    drawn.append(s['label'])
ann = Image.alpha_composite(ann.convert('RGBA'), fill).convert('RGB')
ANN_IMAGE = ann   # panel 3's grain is ringed on this below, once it is chosen

# ── Panel 3: the masked patch of one grain from that crop ────────────────────
meta = json.load(open(ROOT / 'data/processed/grain_metadata.json'))
# Keep clear of the crop edges so the locator ring drawn on panel 2 is not clipped.
MARGIN = 70
in_crop = [
    g for g in meta
    if g['image_name'] == IMAGE
    and x0 + MARGIN <= g['centroid'][0] < x1 - MARGIN
    and y0 + MARGIN <= g['centroid'][1] < y1 - MARGIN
]

def black_fraction(g):
    a = np.asarray(Image.open(ROOT / f"data/processed/patches/{g['patch_filename']}").convert('RGB'))
    return float((a.sum(axis=2) == 0).mean())

grain = min(in_crop, key=lambda g: abs(black_fraction(g) - TARGET_BLACK_FRACTION))
chosen_black = black_fraction(grain)
# Ring the selected grain on panel 2 so the audience can follow one grain across.
gd = ImageDraw.Draw(ANN_IMAGE)
gx, gy = (grain['centroid'][0] - x0) * SCALE, (grain['centroid'][1] - y0) * SCALE
r = 48 * SCALE / 2
gd.rectangle([gx - r, gy - r, gx + r, gy + r], outline=(255, 255, 255), width=4)
ANN_IMAGE.save(ASSETS / 'wf_annotated.png')

patch = Image.open(ROOT / f"data/processed/patches/{grain['patch_filename']}").convert('RGB')
patch.resize((patch.width * 4, patch.height * 4), Image.NEAREST).save(ASSETS / 'wf_patch.png')

json.dump({
    'source_image': IMAGE,
    'crop_xyxy': list(CROP),
    'render_scale': SCALE,
    'polygons_drawn': {k: drawn.count(k) for k in sorted(set(drawn))},
    'patch_grain': {k: grain[k] for k in ('grain_id', 'label', 'centroid', 'patch_filename') if k in grain},
    'patch_black_fraction': round(chosen_black, 3),
    'palette': {k: '#%02X%02X%02X' % v for k, v in CLASS_COLORS.items()},
}, open(Path(__file__).resolve().parent / 'workflow-provenance.json', 'w'), indent=2)

print(f'{IMAGE} crop {CROP}: {len(drawn)} polygons '
      f'({ {k: drawn.count(k) for k in sorted(set(drawn))} }); '
      f'patch {grain["patch_filename"]} ({grain["label"]}, {chosen_black:.0%} masked)')
