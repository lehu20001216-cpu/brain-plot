"""Content-bound receipts written by a figure producer, consumed by deck manifests."""

import hashlib
import json
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def capture(paths):
    return {str(Path(path).resolve()): digest(path) for path in paths}


def seal(stem, inputs):
    """Only seal newly drawn outputs after their captured inputs are still unchanged."""
    if not inputs:
        raise ValueError("figure receipt requires captured producer and data inputs")
    for name, expected in inputs.items():
        if digest(name) != expected:
            raise ValueError(f"figure input changed during generation: {name}")
    images = [Path(f"{stem}.{ext}") for ext in ("png", "svg") if Path(f"{stem}.{ext}").is_file()]
    if not images:
        raise ValueError("figure receipt requires a generated PNG or SVG")
    for image in images:
        receipt = {"version": 1, "figure_sha256": digest(image), "inputs": inputs}
        Path(str(image) + ".provenance.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
