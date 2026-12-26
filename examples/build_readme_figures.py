"""Run the code of README.md and keep its figures in docs/images: python examples/build_readme_figures.py [folder]

Only blocks marked ``python`` run; those marked ``py`` need files of the reader.
"""

import os
from pathlib import Path
import re
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main(folder):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    code = "\n".join(re.findall(r"^```python\n(.*?)^```", readme, re.M | re.S))
    os.chdir(folder)
    exec(compile(code, "README.md", "exec"), {})
    for name in set(re.findall(r'"([^"]+\.png)"', code)):  # 600 dpi loads slowly on a web page
        with Image.open(name) as image:
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            image.save(name, optimize=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "images")
