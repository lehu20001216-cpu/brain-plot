"""Run the repository regressions in separate processes, using synthetic EEG."""

import argparse
import ast
from pathlib import Path
import subprocess
import sys


def _has_pytest_tests(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
        if isinstance(node, ast.ClassDef):
            if node.name.startswith("Test"):
                return True
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    return True
    return False


def commands(test_dir, egl):
    for path in sorted(test_dir.glob("test_*.py")):
        source = path.read_text(encoding="utf-8")
        has_tests = _has_pytest_tests(ast.parse(source))
        if path.name == "test_erp_plot.py":
            yield path.stem, [sys.executable, str(path)]
        elif path.name == "test_source.py":
            yield path.stem, [sys.executable, str(path), *(["--egl"] if egl else [])]
        elif has_tests and "__main__" not in source:
            yield path.stem, [sys.executable, "-m", "pytest", "-q", str(path)]
        else:
            yield path.stem, [sys.executable, str(path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egl", action="store_true", help="Run the real source rendering test under VTK/EGL.")
    parser.add_argument("--list", action="store_true", help="Show the test commands without executing them.")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="MODULE",
        help="Exclude a named test module (without .py). Can be repeated.",
    )
    parser.add_argument("modules", nargs="*", help="Only the named test modules, without .py.")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    jobs = dict(commands(here, args.egl))
    invalid = (set(args.modules) | set(args.exclude)) - jobs.keys()
    if invalid:
        parser.error(f"unknown modules: {', '.join(sorted(invalid))}")
    excluded = set(args.exclude)
    names = [name for name in (args.modules or list(jobs)) if name not in excluded]
    failures = []
    for name in names:
        cmd = jobs[name]
        print(f"{name}: {subprocess.list2cmdline(cmd)}", flush=True)
        if not args.list:
            code = subprocess.run(cmd, cwd=here.parents[1], check=False).returncode
            if code == 5 and "pytest" in cmd:
                print(f"{name}: exit {code} (ERROR: pytest collected 0 tests)", flush=True)
            else:
                print(f"{name}: exit {code}", flush=True)
            if code:
                failures.append(name)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
