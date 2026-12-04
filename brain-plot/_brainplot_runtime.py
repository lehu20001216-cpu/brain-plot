"""Locate the sibling package for a direct, uninstalled CLI invocation."""

from pathlib import Path
import sys


def add_source_checkout():
    # A wheel stores the scripts under brainplot/_scripts instead, and must
    # import its existing installed package rather than a sibling checkout.
    root = Path(__file__).resolve().parent.parent
    if (root / "brainplot" / "__init__.py").is_file() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
