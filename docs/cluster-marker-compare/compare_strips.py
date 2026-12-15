"""Stack the topomap row of the three marker versions (white dots, MNE/paper stars, BESA boxes) into one image.

usage: python compare_strips.py <out.png> <y0> <y1>   (y0, y1: fractions of the figure height)
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path(
    "C:/Users/ASUS/Dropbox/metaphor_production/gn_manuscript/03-ERP_topomap/03_cluster_inference/"
    "brain_plot_01_cluster_based_permutation_0000_0800ms/cluster"
)
BASE = "cluster_stat-masked_columns_t01-t03_topo-bins100ms"


def latest(stem):
    """Newest version of one figure in the cluster folder (versions are _vNN; older ones sit in _history)."""
    return max(DATA.glob(f"{stem}_v*.png"), key=lambda p: int(p.stem.rsplit("_v", 1)[1]))


VERSIONS = [
    ("white-dot (default)", latest(BASE)),
    ("mne-besa (stars)", latest(f"{BASE}_marker-stars")),
    ("besa (boxes)", latest(f"{BASE}_marker-besa")),
]
LABEL_H = 90
WIDTH = 2000

out, y0, y1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 56)
except OSError:
    font = ImageFont.load_default()

strips = []
for name, path in VERSIONS:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    crop = im.crop((int(0.10 * w), int(y0 * h), int(0.93 * w), int(y1 * h)))
    crop = crop.resize((WIDTH, int(crop.height * WIDTH / crop.width)), Image.LANCZOS)
    band = Image.new("RGB", (WIDTH, LABEL_H), "white")
    ImageDraw.Draw(band).text((12, 14), name, fill="black", font=font)
    strip = Image.new("RGB", (WIDTH, LABEL_H + crop.height), "white")
    strip.paste(band, (0, 0))
    strip.paste(crop, (0, LABEL_H))
    strips.append(strip)

canvas = Image.new("RGB", (WIDTH, sum(s.height for s in strips) + 30 * (len(strips) - 1)), "white")
y = 0
for s in strips:
    canvas.paste(s, (0, y))
    y += s.height + 30
canvas.save(out)
print("wrote", out, canvas.size)
