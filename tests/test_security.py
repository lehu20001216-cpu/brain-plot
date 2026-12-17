"""Security regression tests for safe AST query evaluation and no-pickle .npz caches."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import brainplot._readers.tabular as ba
import brainplot._spec.compose as bp_cli
import brainplot._spec.erp_image as eip
import brainplot._spec.erp as ep
import brainplot._safe_query as sq


class _PickleSentinel:
    """Inert pickle payload that records whether __reduce__ was ever deserialized."""

    def __reduce__(self):
        return (print, ("PICKLE_DESERIALIZED_MARKER",))


def _make_pickled_npz(path: Path, **extra_keys: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.empty((), dtype=object)
    arr[()] = _PickleSentinel()
    payload = {"meta": arr}
    for k in extra_keys:
        payload[k] = arr
    np.savez(path, **payload)


def _make_synthetic_epochs(path: Path) -> mne.Epochs:
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    montage_name = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    montage = mne.channels.make_standard_montage(montage_name)
    info.set_montage(montage)
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 2e-6, size=(6, 3, 41))
    events = np.column_stack(
        [
            np.arange(6) * 50,
            np.zeros(6, dtype=int),
            np.array([1, 1, 1, 2, 2, 2], dtype=int),
        ]
    )
    event_id = {"Go": 1, "NoGo": 2}
    metadata = pd.DataFrame(
        {
            "subject_id": ["S01"] * 6,
            "acc": [1, 1, 0, 1, 0, 1],
            "rt_ms": [250.0, 420.0, 610.0, 310.0, 700.0, 390.0],
            "condition": ["Go", "Go", "Go", "NoGo", "NoGo", "NoGo"],
        }
    )
    epochs = mne.EpochsArray(
        data,
        info,
        events=events,
        tmin=-0.1,
        event_id=event_id,
        metadata=metadata,
        baseline=(-0.1, 0.0),
        verbose="error",
    )
    epochs.save(path, overwrite=True, verbose="error")
    return epochs


def test_safe_query_valid_predicates() -> None:
    df = pd.DataFrame(
        {
            "acc": [1, 1, 0, 1, 0],
            "rt_ms": [180.0, 320.0, 450.0, 520.0, 210.0],
            "condition": ["A", "B", "A", "C", "B"],
            "delta": [-3.0, -1.0, 0.0, 2.5, 4.0],
            "rt ms": [180.0, 320.0, 450.0, 520.0, 210.0],
            "flag": [True, False, True, False, True],
            "note": ["ok", None, "`tick`", "ok", None],
        }
    )

    assert sq.eval_query_mask(df, "acc == 1 and rt_ms > 200").tolist() == [False, True, False, True, False]
    assert sq.eval_query_mask(df, "acc != 0 or rt_ms <= 210").tolist() == [True, True, False, True, True]
    assert sq.eval_query_mask(df, "condition in ['A', 'B'] and not (rt_ms >= 450)").tolist() == [
        True,
        True,
        False,
        False,
        True,
    ]
    assert sq.eval_query_mask(df, "condition not in ('C',)").tolist() == [True, True, True, False, True]
    assert sq.eval_query_mask(df, "delta > -2.5 and delta < 3.0").tolist() == [False, True, True, True, False]
    assert sq.eval_query_mask(df, "200 <= rt_ms < 500").tolist() == [False, True, True, False, True]
    assert sq.eval_query_mask(df, "`rt ms` == 320.0").tolist() == [False, True, False, False, False]
    assert sq.eval_query_mask(df, "note == None").tolist() == [False, True, False, False, True]
    assert sq.eval_query_mask(df, "note != None").tolist() == [True, False, True, True, False]
    assert sq.eval_query_mask(df, "note == '`tick`'").tolist() == [False, False, True, False, False]
    assert sq.eval_query_mask(df, "flag and not (acc == 0)").tolist() == [True, False, False, False, False]


@pytest.mark.parametrize(
    "bad_query",
    [
        "(@Path('/tmp/canary.txt').write_text('pwn') > 0) and (acc == 1)",
        "@os.system('echo pwn')",
        "acc.__class__ == int",
        "len(condition) > 0",
        "condition[0] == 'A'",
        "(lambda x: x)(1) == 1",
        "[x for x in [1, 2]] == [1, 2]",
        "rt_ms + 1 > 200",
        "acc is None",
        "__import__('os').system('true')",
        "",
        "   ",
        "`unclosed == 1",
    ],
)
def test_safe_query_rejects_unsafe_expressions(bad_query: str) -> None:
    df = pd.DataFrame({"acc": [1], "rt_ms": [300.0], "condition": ["A"]})
    with pytest.raises(ValueError):
        sq.validate_query(bad_query)
    with pytest.raises(ValueError):
        sq.eval_query_mask(df, bad_query)


def test_all_five_loaders_reject_unsafe_queries() -> None:
    payloads = [
        "(@Path('/tmp/should_not_exist.txt').write_text('X') > 0) and (rt_ms > 0)",
        "rt_ms.__class__ == float",
        "abs(rt_ms) > 0",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        csv_trials = td / "trials.csv"
        pd.DataFrame(
            {
                "subject_id": ["S01", "S01", "S02", "S02"],
                "condition": ["Go", "NoGo", "Go", "NoGo"],
                "acc": [1, 1, 1, 0],
                "rt_ms": [300.0, 410.0, 350.0, 500.0],
            }
        ).to_csv(csv_trials, index=False)

        csv_wide = td / "wide.csv"
        pd.DataFrame(
            {
                "subject_id": ["S01", "S02"],
                "rt_ms": [310.0, 360.0],
                "score": [0.8, 0.9],
            }
        ).to_csv(csv_wide, index=False)

        epo_path = td / "sub01-epo.fif"
        epochs = _make_synthetic_epochs(epo_path)

        # Valid queries still work across all 5 loaders
        df_any, _ = ba.load_any_table(csv_trials, query="acc == 1 and rt_ms < 400")
        assert len(df_any) == 2

        df_beh, _ = ba.aggregate_behavior_table(
            csv_trials, value_col="rt_ms", condition_col="condition", filter_query="acc == 1"
        )
        assert len(df_beh) == 3

        df_wide, _ = ba.load_subject_wide_table(csv_wide, ["rt_ms", "score"], filter_query="rt_ms > 300")
        assert len(df_wide) == 2

        ep_filtered = ep.query_epochs(epochs.copy(), epo_path, ["Go", "NoGo"], "acc == 1")
        assert len(ep_filtered) == 4
        # event_id condition key selection preserved
        ep_ev = ep.query_epochs(epochs.copy(), epo_path, ["Go"], "Go")
        assert len(ep_ev) == 3

        ei_data = eip.load_erp_image_data(epo_path, channels=["Cz"], query="acc == 1 and rt_ms < 500")
        assert ei_data["n_trials_used"] == 4

        # All 5 loaders reject unsafe payloads
        for payload in payloads:
            with pytest.raises(ValueError):
                ba.load_any_table(csv_trials, query=payload)
            with pytest.raises(ValueError):
                ba.aggregate_behavior_table(
                    csv_trials, value_col="rt_ms", condition_col="condition", filter_query=payload
                )
            with pytest.raises(ValueError):
                ba.load_subject_wide_table(csv_wide, ["rt_ms", "score"], filter_query=payload)
            with pytest.raises(ValueError):
                ep.query_epochs(epochs.copy(), epo_path, ["Go", "NoGo"], payload)
            with pytest.raises(ValueError):
                eip.load_erp_image_data(epo_path, channels=["Cz"], query=payload)


def test_brain_plot_cli_validate_and_plot_reject_canary_query() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        csv_path = td / "minimal.csv"
        pd.DataFrame({"subject_id": ["S01", "S02"], "x": [1.0, 2.0], "y": [3.0, 4.0]}).to_csv(csv_path, index=False)
        canary = td / "canary.txt"
        payload = f"(@Path('{canary.as_posix()}').write_text('CANARY_EXECUTED') > 0) and (x > 0)"
        spec_path = td / "spec.json"
        spec = {
            "name": "security_check",
            "panels": [
                {
                    "type": "grammar",
                    "data": str(csv_path),
                    "geom": "scatter",
                    "x": "x",
                    "y": "y",
                    "query": payload,
                }
            ],
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        errs = bp_cli.validate_contract(spec, base_dir=td)
        assert any("query" in e.lower() for e in errs), errs

        res_val = subprocess.run(
            [sys.executable, "-m", "brainplot.cli", "validate", str(spec_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        val_out = res_val.stdout + res_val.stderr
        assert res_val.returncode != 0, val_out
        assert "no such file or directory" not in val_out.lower(), val_out
        assert "query" in val_out.lower(), val_out
        assert not canary.exists()

        res_plot = subprocess.run(
            [sys.executable, "-m", "brainplot.cli", "plot", str(spec_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        plot_out = res_plot.stdout + res_plot.stderr
        assert res_plot.returncode != 0, plot_out
        assert "no such file or directory" not in plot_out.lower(), plot_out
        assert "query" in plot_out.lower(), plot_out
        assert not canary.exists()


def test_erp_load_blocks_pickled_npz_cache() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        data_dir = td / "eeg_data"
        data_dir.mkdir()
        _make_synthetic_epochs(data_dir / "sub01-epo.fif")

        spec = {
            "data": str(data_dir),
            "conditions": {"Go": "Go", "NoGo": "NoGo"},
            "components": [
                {"name": "P3", "channels": ["Cz", "Pz"], "tmin_ms": 100, "tmax_ms": 200, "window_source": "test"}
            ],
            "xlim_ms": [-100, 300],
        }
        # First call populates the legitimate cache path so we know its exact filename.
        data1, times1, _, _ = ep.load(spec)
        cache_dir = ep.out_root(spec) / ".cache"
        cache_files = list(cache_dir.glob("*.npz"))
        assert len(cache_files) == 1
        cache_file = cache_files[0]

        # Replace cache with a crafted pickled object array.
        _make_pickled_npz(cache_file)

        # CLI `erp_plot.py windows` must NOT print PICKLE_DESERIALIZED_MARKER and must recompute cleanly.
        spec_path = td / "erp_spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "brainplot.cli", "erp", "windows", str(spec_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        combined = proc.stdout + proc.stderr
        assert "PICKLE_DESERIALIZED_MARKER" not in combined, combined

        # Direct ep.load() also works and recomputes matching arrays.
        data2, times2, _, _ = ep.load(spec)
        assert np.allclose(data1["all"], data2["all"])
        assert np.allclose(times1, times2)


def test_source_load_and_compute_blocks_pickled_npz_cache(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify source_plot.load_and_compute refuses pickled ga_cache and subj_cache without executing __reduce__."""
    with patch.dict(sys.modules, {"pyvista": types.SimpleNamespace(OFF_SCREEN=True)}):
        import brainplot._spec.source as sp

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        data_dir = td / "src_data"
        data_dir.mkdir()
        epo_path = data_dir / "sub01-epo.fif"
        _make_synthetic_epochs(epo_path)

        spec = {
            "data": str(data_dir),
            "conditions": {"Go": "Go"},
            "windows": [{"name": "P3", "tmin_ms": 100, "tmax_ms": 200}],
            "noise_cov_ms": [-100, 0],
            "baseline_ms": [-100, 0],
            "subjects_dir": str(td),
        }

        # Pre-compute the exact cache directory and filenames that load_and_compute uses.
        src_stub = {"src": "stub"}
        bem_stub = {"bem": "stub"}
        fwd_stub = {"fwd": "stub"}
        info = ep.read_info_any(epo_path)
        geom = sp.geometry_key(info)
        param_dict = {
            "cache_version": 4,
            "forward_digest": sp._model_digest(fwd_stub),
            "src_digest": sp._model_digest(src_stub),
            "bem_digest": sp._model_digest(bem_stub),
            "conditions": ["Go"],
            "query": None,
            "baseline_ms": [-100.0, 0.0],
            "noise_cov_ms": [-100.0, 0.0],
            "method": "dSPM",
            "lambda2": 1.0 / 9.0,
            "loose": 0.2,
            "depth": 0.8,
            "src": "custom-src",
            "bem": "custom-bem",
        }
        param_hash = hashlib.sha256(json.dumps(param_dict, sort_keys=True).encode()).hexdigest()[:24]
        cache_dir = ep.out_root(spec) / ".cache" / "source" / param_hash
        stamps = {"sub01": json.dumps(ep.file_stamp(epo_path))}
        ga_hash = hashlib.sha256((param_hash + geom + json.dumps(stamps, sort_keys=True)).encode()).hexdigest()[:24]
        ga_cache = cache_dir / f"grand_avg_{ga_hash}.npz"
        subj_cache = cache_dir / "sub01.npz"

        _make_pickled_npz(ga_cache, subject_p99="x", outlier_subjects="x", rank="x", contract="x")
        _make_pickled_npz(subj_cache, rank="x", sfreq="x", stamp="x", contract="x")

        # Stop right after both caches are rejected and recomputation starts (at compute_covariance).
        class _RecomputeReached(RuntimeError):
            pass

        with patch.object(sp.mne, "compute_covariance", side_effect=_RecomputeReached("recomputing")):
            with pytest.raises(_RecomputeReached):
                sp.load_and_compute(
                    spec,
                    subjects_dir=td,
                    src=src_stub,
                    bem=bem_stub,
                    fwd=fwd_stub,
                )

        captured = capsys.readouterr()
        assert "PICKLE_DESERIALIZED_MARKER" not in (captured.out + captured.err)


def test_erp_image_condition_rejects_file_write_and_unsafe_payloads() -> None:
    """Verify erp_image condition filtering cannot bypass safe_query into MNE metadata.query()."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        epo_path = td / "sub01-epo.fif"
        _make_synthetic_epochs(epo_path)

        canary_open = td / "canary_open.txt"
        canary_path = td / "canary_path.txt"
        payloads = [
            f"(@open('{canary_open.as_posix()}', 'w').write('PWNED') > 0)",
            f"(@Path('{canary_path.as_posix()}').write_text('PWNED') > 0) and (acc == 1)",
            "acc.__class__ == int",
            "len(condition) > 0",
            "__import__('os').system('true')",
        ]
        for payload in payloads:
            with pytest.raises(ValueError):
                eip.load_erp_image_data(epo_path, channels=["Cz"], condition=payload)
        assert not canary_open.exists()
        assert not canary_path.exists()

        # Legitimate event_id and safe metadata expressions still work via condition.
        ev_data = eip.load_erp_image_data(epo_path, channels=["Cz"], condition="Go")
        assert ev_data["n_trials_used"] == 3
        meta_data = eip.load_erp_image_data(epo_path, channels=["Cz"], condition="acc == 1 and rt_ms < 500")
        assert meta_data["n_trials_used"] == 4


def test_erp_image_condition_hierarchical_event_id() -> None:
    """Verify hierarchical MNE event_id tags work in erp_image without falling back to metadata.query()."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        info = mne.create_info(["Cz"], sfreq=100.0, ch_types="eeg")
        rng = np.random.default_rng(11)
        data = rng.normal(0.0, 2e-6, size=(4, 1, 21))
        events = np.column_stack([np.arange(4) * 50, np.zeros(4, dtype=int), [1, 1, 2, 3]])
        event_id = {"stim/Go": 1, "stim/NoGo": 2, "ctrl/Rest": 3}
        metadata = pd.DataFrame({"rt_ms": [250.0, 310.0, 420.0, 500.0]})
        epochs = mne.EpochsArray(
            data, info, events=events, tmin=-0.1, event_id=event_id, metadata=metadata, verbose="error"
        )
        epo_path = td / "hier-epo.fif"
        epochs.save(epo_path, overwrite=True, verbose="error")

        stim_data = eip.load_erp_image_data(epo_path, channels=["Cz"], condition="stim")
        assert stim_data["n_trials_used"] == 3
        go_data = eip.load_erp_image_data(epo_path, channels=["Cz"], condition="stim/Go")
        assert go_data["n_trials_used"] == 2


def test_safe_query_deep_nesting_raises_value_error_not_recursion_error() -> None:
    """Verify 1500+ nested `not` and deeply nested boolean expressions fail with ValueError."""
    df = pd.DataFrame({"acc": [1, 0], "rt_ms": [300.0, 400.0]})
    deep_queries = [
        "not " * 1500 + "acc == 1",
        "not " * 2000 + "rt_ms > 200",
        "(" * 1500 + "acc == 1" + ")" * 1500,
        "(acc == 1 and " * 1500 + "acc == 1" + ")" * 1500,
        "not (" * 100 + "acc == 1" + ")" * 100,
    ]
    for bad in deep_queries:
        with pytest.raises(ValueError):
            sq.validate_query(bad)
        with pytest.raises(ValueError):
            sq.eval_query_mask(df, bad)

    # Moderate legitimate nesting still works.
    assert sq.eval_query_mask(df, "not (not (acc == 1))").tolist() == [True, False]


def test_safe_query_triple_quoted_strings_and_backtick_columns() -> None:
    """Verify triple-quoted strings and backtick-quoted columns are parsed accurately without silent corruption."""
    df = pd.DataFrame(
        {
            "note": [
                'a"b`x`c',
                "a'b`x`c",
                'a"b__bp_col_0__c',
                'say "hi" @user',
                "plain",
            ],
            "rt ms": [100.0, 200.0, 300.0, 400.0, 500.0],
            "flag col": [True, False, True, False, True],
        }
    )

    # Triple double-quoted string with embedded quote and backticks must not be rewritten as a column identifier.
    assert sq.eval_query_mask(df, 'note == """a"b`x`c"""').tolist() == [True, False, False, False, False]
    # Triple single-quoted string with embedded single quote and backticks.
    assert sq.eval_query_mask(df, "note == '''a'b`x`c'''").tolist() == [False, True, False, False, False]
    # Triple-quoted string containing both quotes and '@' followed by a backtick-quoted column name.
    assert sq.eval_query_mask(df, 'note == """say "hi" @user""" and `rt ms` == 400.0').tolist() == [
        False,
        False,
        False,
        True,
        False,
    ]
    # Backtick-quoted column names adjacent to operators/keywords without spaces.
    assert sq.eval_query_mask(df, "not`flag col` and `rt ms` <= 200.0").tolist() == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert sq.eval_query_mask(df, "`flag col`and`rt ms`==100.0").tolist() == [True, False, False, False, False]

    # Unclosed triple-quoted strings and backticks must raise ValueError.
    for bad in ('note == """unclosed', "note == '''unclosed", "`rt ms == 100.0"):
        with pytest.raises(ValueError):
            sq.validate_query(bad)
        with pytest.raises(ValueError):
            sq.eval_query_mask(df, bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
