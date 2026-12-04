"""Run the repository regressions in separate processes, using synthetic EEG."""
import argparse
import ast
from pathlib import Path
import subprocess
import sys


def commands(test_dir, egl):
    for path in sorted(test_dir.glob("test_*.py")):
        source = path.read_text(encoding="utf-8")
        tests = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
        if path.name == "test_erp_plot.py":
            yield path.stem, [sys.executable, str(path.with_name("check_erp_synthetic.py"))]
        elif path.name == "test_source.py":
            yield path.stem, [sys.executable, str(path), *(["--egl"] if egl else [])]
        elif tests and "__main__" not in source:
            yield path.stem, [sys.executable, "-m", "pytest", "-q", str(path)]
        else:
            yield path.stem, [sys.executable, str(path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egl", action="store_true", help="Run the real source rendering test under VTK/EGL.")
    parser.add_argument("--list", action="store_true", help="Show the test commands without executing them.")
    parser.add_argument("modules", nargs="*", help="Only the named test modules, without .py.")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    jobs = dict(commands(here, args.egl))
    invalid = set(args.modules) - jobs.keys()
    if invalid:
        parser.error(f"unknown modules: {', '.join(sorted(invalid))}")
    names = args.modules or list(jobs)
    failures = []
    for name in names:
        cmd = jobs[name]
        print(f"{name}: {subprocess.list2cmdline(cmd)}", flush=True)
        if not args.list:
            code = subprocess.run(cmd, cwd=here.parents[1], check=False).returncode
            print(f"{name}: exit {code}", flush=True)
            if code:
                failures.append(name)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
