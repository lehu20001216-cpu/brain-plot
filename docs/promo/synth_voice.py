"""Synthesize the 5 Chinese voiceover takes for the brain-plot v5.0 launch promo film.

Uses ``edge-tts`` with ``zh-CN-YunxiNeural`` (``rate="+8%"``, ``pitch="-1Hz"``) and writes
48 kHz mono WAV files into ``docs/promo/_build/audio/takes/``.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path

import edge_tts

PROMO_DIR = Path(__file__).resolve().parent
SCRIPT_PATH = PROMO_DIR / "script.json"
TAKES_DIR = PROMO_DIR / "_build" / "audio" / "takes"

VOICE = "zh-CN-YunxiNeural"
RATE = "+8%"
PITCH = "-1Hz"
LINE_PAUSE_SEC = 0.55


async def _synth_line(text: str, out_mp3: Path) -> None:
    comm = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH)
    await comm.save(str(out_mp3))


def _run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr[-1500:]}")


async def synthesize_all(script_path: Path = SCRIPT_PATH, takes_dir: Path = TAKES_DIR) -> list[Path]:
    script = json.loads(script_path.read_text(encoding="utf-8"))
    takes_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sil_wav = tmp / "silence.wav"
        _run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=mono",
                "-t",
                f"{LINE_PAUSE_SEC:.3f}",
                str(sil_wav),
            ]
        )

        for take in script["takes"]:
            take_name = take["take"]
            parts: list[Path] = []
            for idx, line in enumerate(take["lines"]):
                mp3_path = tmp / f"{take_name}_l{line['id']:02d}.mp3"
                wav_path = tmp / f"{take_name}_l{line['id']:02d}.wav"
                await _synth_line(line["spoken"], mp3_path)
                _run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(mp3_path),
                        "-ar",
                        "48000",
                        "-ac",
                        "1",
                        str(wav_path),
                    ]
                )
                parts.append(wav_path)
                if idx < len(take["lines"]) - 1:
                    parts.append(sil_wav)

            concat_txt = tmp / f"{take_name}_concat.txt"
            concat_txt.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
            out_wav = takes_dir / f"{take_name}.wav"
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    str(out_wav),
                ]
            )
            written.append(out_wav)
            print(f"OK {out_wav.name} ({out_wav.stat().st_size / 1024:.1f} KB)")

    return written


def main() -> None:
    asyncio.run(synthesize_all())


if __name__ == "__main__":
    main()
