#!/usr/bin/env bash
set -euo pipefail

PROMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PROMO_DIR/../.." && pwd)"
BUILD_DIR="$PROMO_DIR/_build"
OUT_DIR="$PROMO_DIR/out"
CINEMATIC_DIR="/tmp/cinematic-skill"
SCRIPTS_DIR="$CINEMATIC_DIR/skills/cinematic-film/scripts"

echo "==> [1/9] Preparing Moh4696/cinematic-skill at $CINEMATIC_DIR"
rm -rf "$CINEMATIC_DIR"
if ! git clone --depth 1 https://github.com/Moh4696/cinematic-skill.git "$CINEMATIC_DIR" 2>/dev/null; then
  mkdir -p "$CINEMATIC_DIR"
  curl -sL https://api.github.com/repos/Moh4696/cinematic-skill/tarball | tar -xz --strip-components=1 -C "$CINEMATIC_DIR"
fi
(cd "$CINEMATIC_DIR" && patch -p1 < "$PROMO_DIR/cinematic_cjk_patch.diff")

echo "==> [2/9] Setting up _build workspace and CJK font symlinks"
mkdir -p "$BUILD_DIR/fonts" "$BUILD_DIR/assets/photos" "$BUILD_DIR/audio/takes" "$OUT_DIR"
cp "$PROMO_DIR/script.json" "$PROMO_DIR/photos.json" "$PROMO_DIR/scene.py" "$BUILD_DIR/"

NOTO_BOLD="$(fc-match -f '%{file}' 'Noto Sans CJK SC:style=Bold' 2>/dev/null || true)"
NOTO_REG="$(fc-match -f '%{file}' 'Noto Sans CJK SC:style=Regular' 2>/dev/null || true)"
NOTO_SERIF="$(fc-match -f '%{file}' 'Noto Serif CJK SC:style=Regular' 2>/dev/null || true)"
[ -n "$NOTO_BOLD" ] || NOTO_BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
[ -n "$NOTO_REG" ] || NOTO_REG="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
[ -n "$NOTO_SERIF" ] || NOTO_SERIF="/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"

ln -sf "$NOTO_BOLD" "$BUILD_DIR/fonts/cond.ttc"
ln -sf "$NOTO_BOLD" "$BUILD_DIR/fonts/label.ttc"
ln -sf "$NOTO_REG" "$BUILD_DIR/fonts/labelm.ttc"
ln -sf "$NOTO_SERIF" "$BUILD_DIR/fonts/serif.ttc"
ln -sf "$NOTO_BOLD" "$BUILD_DIR/fonts/mono.ttc"
ln -sf "$NOTO_REG" "$BUILD_DIR/fonts/hand.ttc"

echo "==> [3/9] Generating 7 real-data QA-verified figures"
MPLBACKEND=Agg python3 "$PROMO_DIR/generate_v5_assets.py"

echo "==> [4/9] Preparing textures and graded photo assets"
python3 "$SCRIPTS_DIR/prep_assets.py" --project "$BUILD_DIR" --grade natural

echo "==> [5/9] Synthesizing Chinese voiceover and building narration track"
python3 "$PROMO_DIR/synth_voice.py"
python3 "$SCRIPTS_DIR/split_takes.py" --project "$BUILD_DIR"
python3 "$SCRIPTS_DIR/build_narration.py" --project "$BUILD_DIR" --lead 0.8 --tail 2.2

echo "==> [6/9] Generating procedural SFX and mixing soundtrack at -15 LUFS"
python3 "$SCRIPTS_DIR/render.py" --project "$BUILD_DIR" --cues
python3 "$SCRIPTS_DIR/build_sfx.py" --project "$BUILD_DIR"
python3 "$SCRIPTS_DIR/mix_soundtrack.py" --project "$BUILD_DIR" --lufs -15.0 --sfx-db -6.0

echo "==> [7/9] Rendering 1080p clean video (--size 1920x1080 --crf 20)"
python3 "$SCRIPTS_DIR/render.py" --project "$BUILD_DIR" --size 1920x1080 --crf 20 \
  --out "$BUILD_DIR/out/clean_1080p.mp4" --audio audio/mix.m4a

echo "==> [8/9] Burning Chinese subtitles (--style clean --crf 23) and exporting SRT"
python3 "$SCRIPTS_DIR/burn_captions.py" --project "$BUILD_DIR" \
  --video "$BUILD_DIR/out/clean_1080p.mp4" --audio audio/mix.m4a \
  --style clean --crf 23 --out "$OUT_DIR/brainplot_v5_promo_cn.mp4"
python3 "$SCRIPTS_DIR/burn_captions.py" --project "$BUILD_DIR" \
  --srt-only --out "$OUT_DIR/brainplot_v5_promo_cn.srt"

echo "==> [9/9] Building 4x4 keyframe contact sheet (14 keyframes)"
python3 - "$OUT_DIR/brainplot_v5_promo_cn.mp4" "$OUT_DIR/contact_sheet.jpg" <<'PY'
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw

mp4 = Path(sys.argv[1])
out_jpg = Path(sys.argv[2])
dur = float(
    subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)

n = 14
times = [round(1.2 + (dur - 2.4) * i / (n - 1), 2) for i in range(n)]
cols, rows = 4, 4
tw, th = 640, 360
sheet = Image.new("RGB", (cols * tw, rows * th), (12, 15, 24))
draw = ImageDraw.Draw(sheet)

with tempfile.TemporaryDirectory() as td:
    for idx, ts in enumerate(times):
        png = Path(td) / f"f{idx:02d}.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", str(png)],
            check=True,
        )
        im = Image.open(png).convert("RGB").resize((tw, th), Image.LANCZOS)
        x = (idx % cols) * tw
        y = (idx // cols) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x + 8, y + 8, x + 110, y + 34], fill=(0, 0, 0))
        draw.text((x + 14, y + 14), f"t={ts:05.2f}s", fill=(240, 244, 248))

sheet.save(out_jpg, quality=90)
print(f"wrote {out_jpg} ({out_jpg.stat().st_size / 1024:.1f} KB)")
PY

echo "==> Done! Outputs:"
ls -lh "$OUT_DIR/brainplot_v5_promo_cn.mp4" "$OUT_DIR/brainplot_v5_promo_cn.srt" "$OUT_DIR/contact_sheet.jpg"
