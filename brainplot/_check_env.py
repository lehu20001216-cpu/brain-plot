"""Environment check for brainplot, standard library only (works before MNE is installed):

    brainplot check-env
    python3 -m brainplot.cli check-env

Prints this interpreter, the versions of required and optional packages, whether Arial/Helvetica/Arimo is available,
and "OK" or what to install. Run it with the Python you will use for brainplot.
"""

import importlib
import sys

NEED = {
    "mne": (1, 7),
    "matplotlib": (3, 8),
    "numpy": (1, 23),
    "scipy": (1, 9),
    "pandas": (1, 5),
    "h5py": (3, 8),
    "h5io": (0, 2),
}
OPTIONAL = {
    "pymatreader": "epoched EEGLAB .set input (brainplot[eeglab])",
    "pyvista": "3D brain source maps (brainplot[source]); also needs fsaverage",
    "nibabel": "NIfTI neuroimaging volumes (brainplot[neuro])",
    "nilearn": "neuroimaging slice/glass/surface plots (brainplot[neuro])",
    "openpyxl": ".xlsx / .xlsm Excel tables (brainplot[excel])",
    "xlrd": "legacy .xls Excel tables (brainplot[excel])",
}


def version(mod):
    parts = []
    for p in str(getattr(mod, "__version__", "0")).split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def main():
    problems = []
    print(f"python      {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 10):
        problems.append("Python 3.10 or newer is needed")
    for name, low in NEED.items():
        try:
            mod = importlib.import_module(name)
            ok = version(mod) >= low
            print(f"{name:11s} {mod.__version__}" + ("" if ok else f"  (need ≥ {'.'.join(map(str, low))})"))
            if not ok:
                problems.append(f"upgrade {name} to ≥ {'.'.join(map(str, low))}")
        except ImportError:
            print(f"{name:11s} missing")
            problems.append(f"install {name}")
    for name, why in OPTIONAL.items():
        try:
            print(f"{name:11s} {getattr(importlib.import_module(name), '__version__', '?')}")
        except ImportError:
            print(f"{name:11s} missing ({why})")
    bundled_arimo = False
    try:
        from brainplot._house import register_bundled_fonts

        register_bundled_fonts()
        bundled_arimo = True
    except Exception:
        pass
    fonts = []
    for f in ("Arimo", "Arial", "Helvetica"):
        try:
            from matplotlib import font_manager

            font_manager.findfont(f, fallback_to_default=False)  # raises when the family is not installed
            fonts.append(f)
        except Exception:
            pass
    font_msg = (
        f"{fonts[0]}" + (" (bundled)" if fonts[0] == "Arimo" and bundled_arimo else "")
        if fonts
        else "no Arimo/Arial/Helvetica: matplotlib uses DejaVu Sans (wider; layout checks still hold)"
    )
    print(f"font        {font_msg}")
    print("OK" if not problems else "PROBLEMS: " + "; ".join(problems) + "  →  pip install -e .")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
