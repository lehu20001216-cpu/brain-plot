"""One-off Stage 2 acceptance check: synthetic legacy PNG parity.

Usage: python tests/check_core_pixel_parity.py BASELINE_CHECKOUT CANDIDATE_CHECKOUT
Runs both checkouts with this interpreter, one Matplotlib config, and temporary
synthetic inputs. Neither checkout is modified. The comparison is decoded RGBA,
not PNG metadata or file hashes. This is separate from the future pytest-mpl suite.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def render(tree, dest):
    dest.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(tree))
    test_dir = tree / "tests"
    if not test_dir.is_dir():
        test_dir = tree / "brain-plot" / "test"
    sys.path.insert(0, str(test_dir))
    from test_tfr import make_synthetic_dataset
    from test_cluster import make_synthetic_run, T01, T03
    import brainplot._spec.erp as ep
    import brainplot._spec.microstate as ms
    import brainplot._spec.tfr as tf
    import brainplot._spec.cluster as cl
    import brainplot._spec.compose as comp
    import mne
    import numpy as np
    import pandas as pd

    mne.set_log_level("error")
    examples = dest / "examples"
    shutil.copytree(tree / "examples" / "specs", examples / "specs")
    shutil.copy(tree / "examples" / "make_demo_data.py", examples / "make_demo_data.py")
    subprocess.run([sys.executable, str(examples / "make_demo_data.py")], check=True)
    sp = examples / "specs"
    out = dest / "results"
    out.mkdir()

    def render(name, func, spec):
        from matplotlib.figure import Figure
        from unittest.mock import patch

        original = Figure.savefig
        saved = []

        def capture(self, path, *args, **kwargs):
            result = original(self, path, *args, **kwargs)
            if str(path).lower().endswith(".png"):
                saved.append(Path(path))
            return result

        with patch.object(Figure, "savefig", capture):
            func(spec)
        assert saved, name
        for i, path in enumerate(dict.fromkeys(saved)):
            shutil.copyfile(path, out / f"{name}-{i + 1}.png")
        print("CASE", name, len(saved), flush=True)

    for name in ["p3_combo", "p3_combo_inset", "grid_by_condition"]:
        render(name, ep.plot, ep.read_spec(sp / f"{name}.json"))
    erp = ep.read_spec(sp / "p3_combo.json")
    render(
        "erp_wave",
        ep.plot,
        {
            **erp,
            "kind": "erp",
            "channels": ["CPz", "Pz"],
            "components": [{k: v for k, v in c.items() if k != "channels"} for c in erp["components"]],
        },
    )
    render("erp_topo", ep.plot, {**erp, "kind": "topo"})
    mspec = ms.read_microstate_spec(sp / "microstate_k4.json")
    render("microstate_butterfly_ribbon", ms.plot, mspec)
    render("microstate_gfp", ms.plot, {**mspec, "blocks": ["topo", "gfp"]})

    epochs = dest / "epochs"
    make_synthetic_dataset(epochs)
    tf_spec = {
        "data": str(epochs),
        "conditions": {"burst": "10 Hz Burst", "phase": "5 Hz Phase", "noise": "Noise Only"},
        "channels": ["Fz", "Cz"],
        "measure": "power",
        "xlim_ms": [-500, 1500],
        "baseline_ms": [-500, -200],
        "windows": [{"name": "alpha", "fmin": 8, "fmax": 12, "tmin_ms": 300, "tmax_ms": 600}],
    }
    render("tfr_power", tf.plot, tf_spec)
    # ITC must not inherit the power baseline specification.
    itc = {k: v for k, v in tf_spec.items() if k not in ("windows", "baseline_ms")}
    render("tfr_itc", tf.plot, {**itc, "measure": "itc"})
    root = dest / "cluster"
    root.mkdir()
    run = make_synthetic_run(root)
    c = {"data": str(run), "tests": [T01, T03]}
    render("cluster_columns", cl.plot, c)
    render("cluster_contours", cl.plot, {**c, "display": "contour"})
    render("cluster_waves", cl.plot, {**c, "layout": "waves", "waves_channels": ["Cz", "Pz"]})

    # PR #3 gallery ERP traces, with and without a precomputed in-spec SEM band.
    rng = np.random.default_rng(42)
    times = np.arange(-150, 601, 10)
    rows = []
    for j, g in enumerate(("Group A", "Group B", "Group C")):
        for sub in range(12):
            for cond, sign in (("Compatible", -1), ("Conflict", 1)):
                y = (
                    (-2.0 - j * 0.9 - sign * 0.5) * np.exp(-(((times - 198 - 12 * j) / 51) ** 2))
                    + (2.5 + j * 1.15 + sign * 0.4) * np.exp(-(((times - 405 - 18 * j) / 95) ** 2))
                    + rng.normal(0, 0.35, times.size)
                )
                rows.extend((g, f"{g[-1]}{sub:02d}", cond, t, "Cz", v) for t, v in zip(times, y))
    pd.DataFrame(rows, columns=["group", "subject_id", "condition", "time_ms", "channel", "value_uv"]).to_csv(
        dest / "demo-erp.csv", index=False
    )
    for preset in ("brain-paper", "brain-editorial", "brain-accessible", "brain-talk"):
        panels = [
            {
                "type": "erp_table",
                "data": "demo-erp.csv",
                "channel": "Cz",
                "value_col": "value_uv",
                "error": "sem",
                "conditions": [cond],
                "title": cond,
                "windows": [{"tmin_ms": 180, "tmax_ms": 250}],
            }
            for cond in ("Compatible", "Conflict")
        ]
        record = comp.compose_figure(
            {
                "name": preset,
                "preset": preset,
                "layout": {"cols": 2, "rows": 1},
                "width_mm": 180,
                "height_mm": 82,
                "panels": panels,
                "title": "Conflict and compatibility",
                "subtitle": "Synthetic ERP  |  Cz  |  negative up",
                "out_dir": str(dest),
            },
            dest,
        )
        shutil.copyfile(record["outputs"]["png"], out / f"compose-{preset}-1.png")
        print("CASE compose", preset, flush=True)


def compare(baseline, candidate, *, allow_self=False):
    import numpy as np
    from PIL import Image

    baseline = Path(baseline).resolve()
    candidate = Path(candidate).resolve()
    if baseline == candidate and not allow_self:
        raise SystemExit(
            f"Refusing no-op self-comparison ({baseline} == {candidate}). "
            "Pass two distinct checkouts, --git-base <ref>, or --allow-self."
        )

    with tempfile.TemporaryDirectory(prefix="brainplot-pixel-parity-") as directory:
        root = Path(directory)
        env = dict(
            os.environ,
            MPLCONFIGDIR=str(root / "mpl"),
            XDG_CACHE_HOME=str(root / "cache"),
            _MNE_FAKE_HOME_DIR=str(root / "mne"),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        (root / "mne").mkdir()
        # Do not let an externally supplied PYTHONPATH shadow either checkout.
        env.pop("PYTHONPATH", None)
        for label, checkout in (("baseline", baseline), ("candidate", candidate)):
            subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--render", str(checkout), str(root / label)],
                env=env,
                cwd=root,
                check=True,
            )
        a, b = [{p.name: p for p in (root / side / "results").glob("*.png")} for side in ("baseline", "candidate")]
        if not a or a.keys() != b.keys():
            raise AssertionError(f"Different or empty render sets: {sorted(a.keys() ^ b.keys())}")
        mismatches = []
        for name in sorted(a):
            with Image.open(a[name]) as x, Image.open(b[name]) as y:
                if x.size != y.size:
                    mismatches.append(name)
                    print(f"{name}: different dimensions {x.size} vs {y.size}")
                    continue
                count = int(np.any(np.asarray(x.convert("RGBA")) != np.asarray(y.convert("RGBA")), axis=-1).sum())
                print(f"{name}: {count} changed pixels at {x.width}x{x.height}")
                if count:
                    mismatches.append(name)
        if mismatches:
            raise AssertionError(f"Pixel mismatches: {', '.join(mismatches)}")
        print(f"{len(a)} of {len(a)} images exactly identical (RGBA)")


def compare_git_base(base_ref, repo_dir=None):
    repo = Path(repo_dir or Path(__file__).resolve().parents[1]).resolve()
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify", base_ref], text=True).strip()
    head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    print(f"Comparing baseline {base_ref} ({base_sha[:12]}) vs working tree at {head_sha[:12]}", flush=True)
    with tempfile.TemporaryDirectory(prefix="brainplot-parity-base-") as tmp:
        worktree = Path(tmp) / "baseline"
        subprocess.run(
            ["git", "-C", str(repo), "worktree", "add", "--detach", str(worktree), base_sha],
            check=True,
        )
        try:
            compare(worktree, repo)
        finally:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)],
                check=False,
            )


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "--render":
        render(*map(Path, args[1:]))
    elif len(args) in (2, 3) and args[0] == "--git-base":
        compare_git_base(args[1], args[2] if len(args) == 3 else None)
    elif len(args) == 3 and args[0] == "--allow-self":
        compare(Path(args[1]), Path(args[2]), allow_self=True)
    elif len(args) == 2:
        compare(Path(args[0]), Path(args[1]))
    else:
        raise SystemExit(__doc__)
