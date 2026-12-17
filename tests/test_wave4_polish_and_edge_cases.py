"""Regression tests for Wave 4 Batch 4A-2 polish & edge-case remediation."""

from __future__ import annotations

import datetime
import json
import struct
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp
from brainplot import _house
from brainplot._adapters import is_spec_input
from brainplot._render.topomap import draw_topomap
from brainplot.ppt import ppt_context

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Top-level bp.mosaic lazy export & callable module
# ---------------------------------------------------------------------------


def test_bp_mosaic_lazy_export_and_callable() -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import brainplot as bp\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib eagerly imported'\n"
        "assert 'mne' not in sys.modules, 'mne eagerly imported'\n"
        "assert 'brainplot.mosaic' not in sys.modules, 'brainplot.mosaic eagerly imported'\n"
        "assert 'mosaic' in bp.__all__\n"
        "assert 'mosaic' in dir(bp)\n"
        "m_mod = bp.mosaic\n"
        "assert 'brainplot.mosaic' in sys.modules\n"
        "assert callable(m_mod)\n"
        "assert hasattr(m_mod, 'Mosaic') and hasattr(m_mod, 'subfig_grid')\n"
        "import brainplot.mosaic\n"
        "assert callable(bp.mosaic), 'submodule import clobbered callable bp.mosaic'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    with bp.mosaic([["left", "right"]], figsize=(6.0, 2.5), dpi=100) as m:
        m["left"].plot([0, 1], [0, 1])
        m["right"].plot([0, 1], [1, 0])
        disp = m.to_display()
    try:
        assert isinstance(disp, bp.Display)
        assert len(disp.fig.axes) == 2
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 2. Large-file streaming inspect (bounded memory, row count, schema/preview)
# ---------------------------------------------------------------------------


def test_streaming_inspect_large_csv_and_sef_bounded_memory(tmp_path: Path) -> None:
    # Write a ~38 MB synthetic CSV (exceeds 32 MB exact-count threshold)
    large_csv = tmp_path / "large_eeg_table.csv"
    header = "time_ms,channel,condition,value\n"
    row_line = "125.0,Cz,Target,3.141592653589793\n"
    target_bytes = 38 * 1024 * 1024
    rows_per_block = 5000
    block = row_line * rows_per_block
    n_blocks = (target_bytes // len(block)) + 1
    expected_rows = n_blocks * rows_per_block
    with open(large_csv, "w", encoding="utf-8", newline="") as fh:
        fh.write(header)
        for _ in range(n_blocks):
            fh.write(block)
    actual_size = large_csv.stat().st_size
    assert actual_size > 36 * 1024 * 1024

    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        rep = bp.inspect(large_csv)
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert elapsed < 3.0, f"Streaming inspect of 38 MB CSV took too long: {elapsed:.2f}s"
    assert peak_bytes < 16 * 1024 * 1024, (
        f"Streaming inspect allocated {peak_bytes / (1024 * 1024):.1f} MB for a {actual_size / (1024 * 1024):.1f} MB CSV"
    )
    leg = rep["details"]["legacy_inspect"]
    assert leg["columns"] == ["time_ms", "channel", "condition", "value"]
    assert leg["n_rows_sampled"] == 200
    assert leg["row_count_estimated"] is True
    assert leg["row_count_method"] == "estimated_from_sample"
    assert abs(leg["n_rows"] - expected_rows) / expected_rows < 0.05
    assert leg["shape"] == [leg["n_rows"], 4]
    assert leg["file_size_bytes"] == actual_size
    assert len(leg["preview"]) == 5
    assert leg["preview"][0]["channel"] == "Cz"

    # Small CSV should report exact row count
    small_csv = tmp_path / "small.csv"
    small_csv.write_text("time_ms,channel,value\n0,Fz,1.0\n10,Fz,2.0\n20,Fz,3.0\n", encoding="utf-8")
    rep_small = bp.inspect(small_csv)
    leg_small = rep_small["details"]["legacy_inspect"]
    assert leg_small["n_rows"] == 3
    assert leg_small["row_count_estimated"] is False
    assert leg_small["row_count_method"] == "exact"
    assert leg_small["shape"] == [3, 3]

    # Delimited .txt file should also inspect cleanly
    txt_tbl = tmp_path / "scores.txt"
    txt_tbl.write_text("subject_id\trt_ms\tcondition\nS01\t310\tA\nS02\t340\tB\n", encoding="utf-8")
    rep_txt = bp.inspect(txt_tbl)
    assert rep_txt["software"] == "tabular"
    assert rep_txt["details"]["legacy_inspect"]["columns"] == ["subject_id", "rt_ms", "condition"]
    assert rep_txt["details"]["legacy_inspect"]["n_rows"] == 2

    # Delimited .txt connectivity matrix should also be attributed to software='tabular'
    txt_conn = tmp_path / "conn_matrix.txt"
    txt_conn.write_text(
        "label\tFz\tCz\tPz\nFz\t1.0\t0.6\t0.2\nCz\t0.6\t1.0\t0.5\nPz\t0.2\t0.5\t1.0\n",
        encoding="utf-8",
    )
    rep_conn = bp.inspect(txt_conn)
    assert rep_conn["software"] == "tabular"
    assert rep_conn["artifact_type"] == "connectivity_matrix"
    assert rep_conn["details"]["legacy_inspect"]["n_rows"] == 3

    # Non-tabular plain-text .txt file should remain unknown
    prose_txt = tmp_path / "notes.txt"
    prose_txt.write_text("Just a plain sentence without tabular delimiters.\n", encoding="utf-8")
    rep_prose = bp.inspect(prose_txt)
    assert rep_prose["software"] == "unknown"
    assert rep_prose["artifact_type"] == "unknown"

    # Large Cartool .sef file should only read 34-byte header, not whole file
    large_sef = tmp_path / "large.sef"
    hdr = struct.pack("<4siiif", b"SE01", 64, 0, 50000, 500.0) + b"\x00" * 14
    with open(large_sef, "wb") as fh:
        fh.write(hdr)
        fh.seek(8 * 1024 * 1024 - 1)
        fh.write(b"\x00")
    tracemalloc.start()
    try:
        rep_sef = bp.inspect(large_sef)
        _, sef_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert sef_peak < 1 * 1024 * 1024
    assert rep_sef["software"] == "cartool"
    assert rep_sef["n_channels"] == 64
    assert rep_sef["n_times"] == 50000
    assert rep_sef["sfreq"] == pytest.approx(500.0)


# ---------------------------------------------------------------------------
# 3. 64-channel cluster raster y-axis tick thinning & QA pass
# ---------------------------------------------------------------------------


def test_cluster_raster_64ch_ytick_thinning_and_small_unchanged() -> None:
    rng = np.random.default_rng(7)
    times = np.linspace(-0.1, 0.5, 100)

    # High-density 64-channel montage: must thin y-ticks and pass Tier-1 text_overlap QA
    chs64 = [f"Ch{i + 1:02d}" for i in range(64)]
    vals64 = rng.normal(size=(64, 100))
    sig64 = np.zeros_like(vals64, dtype=bool)
    sig64[12:24, 35:65] = True

    disp64 = bp.stats.plot(vals64, kind="cluster", times=times, channels=chs64, sig_mask=sig64)
    try:
        shown_ticks = [t.get_text() for t in disp64.ax.get_yticklabels()]
        assert 4 <= len(shown_ticks) < 64
        assert shown_ticks[0] == "Ch01"
        qa = disp64.qa()
        overlap_checks = [c for c in qa["checks"] if c["check_id"] == "text_overlap"]
        assert overlap_checks and all(c["severity"] == "PASS" for c in overlap_checks), overlap_checks
        assert qa["fail_count"] == 0, [c for c in qa["checks"] if c["severity"] == "FAIL"]
    finally:
        disp64.close()

    # Small channel count (<= 20): all channel labels must remain intact
    chs12 = [f"E{i + 1}" for i in range(12)]
    vals12 = rng.normal(size=(12, 100))
    disp12 = bp.stats.plot(vals12, kind="cluster", times=times, channels=chs12)
    try:
        shown12 = [t.get_text() for t in disp12.ax.get_yticklabels()]
        assert shown12 == chs12
    finally:
        disp12.close()


# ---------------------------------------------------------------------------
# 4. Single-channel topomap IndexError -> informative ValueError
# ---------------------------------------------------------------------------


def test_single_channel_topomap_raises_informative_value_error() -> None:
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info1 = mne.create_info(["Cz"], sfreq=100.0, ch_types="eeg")
    info1.set_montage(montage)
    ev1 = mne.EvokedArray(np.ones((1, 20)) * 2e-6, info1, tmin=-0.1)

    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.topo.plot(ev1, time=0.0)

    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.topo.plot([2.0], info1, unit="uV")

    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.topo.plot(ev1, times=[0.0, 0.05], kind="row")

    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.topo.plot([2.0], info=info1, kind="psd")

    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.topo.plot([2.0], info=info1, uncertainty=[0.5], kind="uncertainty", unit="uV")

    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match="at least 2 channels"):
            draw_topomap([2.0], info1, axes=ax)
        with pytest.raises(ValueError, match="at least 2 channels"):
            bp._slide_helpers.topomap(ax, np.array([2.0]), info1, vmax=3.0)
        with pytest.raises(ValueError, match="at least 2 channels"):
            bp.topomap(ax, np.array([2.0]), info1, vmax=3.0)
        with pytest.raises(ValueError, match="at least 2 channels"):
            bp._slide_helpers.topomap_grid(np.array([2.0]), info1, None)
    finally:
        plt.close(fig)

    # 2-channel topomap continues to work cleanly
    info2 = mne.create_info(["Fz", "Cz"], sfreq=100.0, ch_types="eeg")
    info2.set_montage(montage)
    disp2 = bp.topo.plot([1.0, -1.0], info2, unit="uV")
    try:
        assert isinstance(disp2, bp.Display)
        assert len(disp2.ax.images) >= 1
    finally:
        disp2.close()


# ---------------------------------------------------------------------------
# 5. `kind` column name conflict round-trip
# ---------------------------------------------------------------------------


def test_kind_column_name_no_conflict_roundtrip(tmp_path: Path) -> None:
    dict_kind = {"kind": ["A", "A", "B", "B"], "rt_ms": [300.0, 320.0, 400.0, 420.0]}
    df_kind = pd.DataFrame(dict_kind)

    # Columnar dict with a 'kind' column must NOT be misclassified as a declarative spec
    assert is_spec_input(dict_kind) is False
    assert is_spec_input({"kind": "erp", "data": "spec.json"}) is True
    assert is_spec_input({"kind": "behavior"}) is True

    for disp in (
        bp.plot(df_kind, x="kind", y="rt_ms"),
        bp.behavior.plot(df_kind, x="kind", y="rt_ms", kind="box"),
        bp.stats.plot(df_kind, x="kind", y="rt_ms", kind="paired"),
        bp.plot(dict_kind, x="kind", y="rt_ms"),
        bp.behavior.plot(dict_kind, x="kind", y="rt_ms", kind="bar"),
        bp.stats.plot(dict_kind, x="kind", y="rt_ms", kind="paired"),
    ):
        try:
            assert isinstance(disp, bp.Display)
        finally:
            disp.close()

    csv_path = tmp_path / "with_kind_col.csv"
    df_kind.to_csv(csv_path, index=False)
    rep = bp.inspect(csv_path)
    assert "kind" in rep["details"]["legacy_inspect"]["columns"]
    bundle = bp.load(csv_path)
    assert bundle.artifact_type == "table"
    for disp in (
        bp.plot(bundle, x="kind", y="rt_ms"),
        bp.plot(bundle, kind="raincloud", x="kind", y="rt_ms"),
        bp.plot(bundle),
    ):
        try:
            assert isinstance(disp, bp.Display)
        finally:
            disp.close()


# ---------------------------------------------------------------------------
# 6. High-density butterfly PNG & SVG export performance, colors & QA
# ---------------------------------------------------------------------------


def test_butterfly_64ch_png_svg_performance_and_qa(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    times = np.linspace(-0.2, 0.8, 1000)
    data64 = rng.normal(scale=2.5, size=(64, 1000))

    t0 = time.perf_counter()
    disp = bp.microstate.plot(data64, kind="butterfly", times=times, unit="uV", show_gfp=True)
    t_plot = time.perf_counter() - t0
    try:
        # Background traces rendered via a single LineCollection rather than 64 Line2D objects
        lcs = [c for c in disp.ax.collections if isinstance(c, mcollections.LineCollection)]
        assert len(lcs) == 1
        assert len(disp.ax.lines) <= 2  # GFP trace (+ optional zero reference)

        expected_trace, expected_gfp = _house.resolve_butterfly_colors("brain-paper")
        lc_hex = mcolors.to_hex(lcs[0].get_colors()[0][:3]).upper()
        assert lc_hex == expected_trace.upper()
        gfp_hex = mcolors.to_hex(disp.ax.lines[-1].get_color()).upper()
        assert gfp_hex == expected_gfp.upper()

        png_path = tmp_path / "butterfly_64ch.png"
        svg_path = tmp_path / "butterfly_64ch.svg"
        t0 = time.perf_counter()
        disp.save(png_path, dpi=300, bbox_inches=None)
        t_png = time.perf_counter() - t0
        t0 = time.perf_counter()
        disp.save(svg_path)
        t_svg = time.perf_counter() - t0

        assert png_path.is_file() and png_path.stat().st_size > 1000
        assert svg_path.is_file() and svg_path.stat().st_size < 300 * 1024, (
            f"64ch SVG should be compact (<300 KB), got {svg_path.stat().st_size / 1024:.1f} KB"
        )
        assert t_plot + t_png + t_svg < 5.0, (
            f"64ch butterfly render+export too slow: plot={t_plot:.2f}s png={t_png:.2f}s svg={t_svg:.2f}s"
        )

        qa = disp.qa(png_path=png_path, svg_path=svg_path, dpi=300)
        assert qa["fail_count"] == 0, [c for c in qa["checks"] if c["severity"] == "FAIL"]
        svg_checks = [c for c in qa["checks"] if c["check_id"] == "svg_editable_text"]
        assert svg_checks and all(c["severity"] == "PASS" for c in svg_checks)
    finally:
        disp.close()

    # Dark-slide PPT compatibility on high-density LineCollection butterfly
    with ppt_context(dark_slide=True):
        disp_dark = bp.microstate.plot(data64, kind="butterfly", times=times, unit="uV", show_gfp=True)
        try:
            expected_trace_d, expected_gfp_d = _house.resolve_butterfly_colors()
            lcs_d = [c for c in disp_dark.ax.collections if isinstance(c, mcollections.LineCollection)]
            assert len(lcs_d) == 1
            assert mcolors.to_hex(lcs_d[0].get_colors()[0][:3]).upper() == expected_trace_d.upper()
            assert mcolors.to_hex(disp_dark.ax.lines[-1].get_color()).upper() == expected_gfp_d.upper()
        finally:
            disp_dark.close()


# ---------------------------------------------------------------------------
# 7. JSON preview normalization (lists/arrays/timestamps) & >8 MB JSON row-count
# ---------------------------------------------------------------------------


def test_json_inspect_list_valued_cells_and_non_json_scalars(tmp_path: Path) -> None:
    from brainplot._readers.tabular import _df_preview_records

    json_path = tmp_path / "nested_table.json"
    rows = [
        {"id": 1, "tags": ["a", "b"], "scores": [1.0, 2.5], "meta": {"group": "ctrl", "valid": True}},
        {"id": 2, "tags": ["c"], "scores": [3.0], "meta": {"group": "exp", "valid": False}},
    ]
    json_path.write_text(json.dumps(rows), encoding="utf-8")

    rep = bp.inspect(json_path)
    assert rep["software"] == "tabular"
    assert rep["artifact_type"] != "unknown"
    serialized = json.dumps(rep)
    assert isinstance(serialized, str) and len(serialized) > 0
    leg = rep["details"]["legacy_inspect"]
    assert leg["n_rows"] == 2
    assert leg["row_count_estimated"] is False
    assert leg["row_count_method"] == "exact"
    assert leg["preview"][0]["tags"] == ["a", "b"]
    assert leg["preview"][0]["meta"] == {"group": "ctrl", "valid": True}

    # Direct unit test on _df_preview_records with containers, arrays, timestamps, bytes, NaNs/Infs
    df_mixed = pd.DataFrame(
        [
            {
                "list_col": ["x", float("nan"), np.int64(7)],
                "tuple_col": (1, float("inf")),
                "dict_col": {"arr": np.array([1.5, np.nan]), "flag": np.bool_(True)},
                "arr_col": np.array([10, 20]),
                "ts_col": pd.Timestamp("2026-01-15T12:30:00"),
                "dt_col": datetime.datetime(2026, 1, 15, 8, 0, 0),
                "nat_col": pd.NaT,
                "bytes_col": b"eeg-bytes",
                "nan_col": float("nan"),
                "np_val": np.float32(2.5),
            }
        ]
    )
    preview = _df_preview_records(df_mixed, max_rows=5)
    assert len(preview) == 1
    row0 = preview[0]
    assert row0["list_col"] == ["x", None, 7]
    assert row0["tuple_col"] == [1, None]
    assert row0["dict_col"] == {"arr": [1.5, None], "flag": True}
    assert row0["arr_col"] == [10, 20]
    assert row0["ts_col"].startswith("2026-01-15T12:30:00")
    assert row0["dt_col"] == "2026-01-15T08:00:00"
    assert row0["nat_col"] is None
    assert row0["bytes_col"] == "eeg-bytes"
    assert row0["nan_col"] is None
    assert row0["np_val"] == pytest.approx(2.5)
    # Must serialize cleanly to strict JSON (allow_nan=False)
    json.dumps(preview, allow_nan=False)


def test_large_json_with_few_large_records_marks_row_count_estimated(tmp_path: Path) -> None:
    # Create a >8 MB JSON array with 90 records of ~100 KB each (~9 MB total).
    # Only ~5 records fit in the 512 KB bounded head chunk (< 200), so row_count_estimated MUST be True.
    large_json = tmp_path / "large_records.json"
    pad = "x" * (100 * 1024)
    n_total = 90
    with open(large_json, "w", encoding="utf-8") as fh:
        fh.write("[\n")
        for i in range(n_total):
            rec = json.dumps({"id": i, "payload": pad})
            fh.write(rec + (",\n" if i < n_total - 1 else "\n"))
        fh.write("]\n")
    assert large_json.stat().st_size > 8 * 1024 * 1024

    rep = bp.inspect(large_json)
    assert rep["software"] == "tabular"
    assert rep["artifact_type"] != "unknown"
    leg = rep["details"]["legacy_inspect"]
    assert 1 <= leg["n_rows_sampled"] < 200
    assert leg["row_count_estimated"] is True
    assert leg["row_count_method"] != "exact"
    assert leg["row_count_method"] == "sampled_bound"
    json.dumps(rep, allow_nan=False)
