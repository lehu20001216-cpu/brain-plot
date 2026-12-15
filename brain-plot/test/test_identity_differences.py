"""python -m pytest test_identity_differences.py (2026-11-16, meeting-13 retro D1/D2).

D1: combo figures take `differences` (NoGo − Go maps of the meeting-9 ERP layout), computed per subject.
D2: microstate figures take state names and order from the templates file's `state_names`.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import erp_plot as ep  # noqa: E402
import microstate_plot as msp  # noqa: E402

NAMES = ["S1-P1N1", "S2-N2", "S3-P3", "S4-NoGO late", "S5-Go late"]


def save(tmp_path, names):
    path = tmp_path / "t.npz"
    np.savez(path, centers=np.random.default_rng(0).normal(size=(len(names), 4)), state_names=np.array(names))
    return {"templates": str(path)}


def test_names_and_order_come_from_the_templates_file(tmp_path):
    shuffled = [NAMES[i] for i in (2, 0, 1, 3, 4)]  # file index 0 holds S3-P3
    ident = msp.state_identity(save(tmp_path, shuffled), 5)
    assert ident["names"] == shuffled
    assert [ident["names"][i] for i in ident["order"]] == NAMES  # positions follow the S numbers
    assert ident["colors"][1] == msp.STATE_COLOURS[0]  # S1 keeps the first house colour wherever it is stored
    assert ident["source"] == "template state_names"


def test_gapped_numbers_keep_their_colour(tmp_path):
    ident = msp.state_identity(save(tmp_path, NAMES[:3] + ["S5-Go late", "S6-Go very late"]), 5)
    assert [ident["colors"][i] for i in range(5)] == [msp.STATE_COLOURS[n] for n in (0, 1, 2, 4, 5)]


def test_names_reject_duplicates_out_of_range_and_a_conflicting_order(tmp_path):
    for bad in (NAMES[:4] + ["S11-x"], NAMES[:4] + ["S1-P1N1"], NAMES[:4] + ["late"]):
        with pytest.raises(SystemExit):
            msp.state_identity(save(tmp_path, bad), 5)
    spec = dict(save(tmp_path, NAMES), order=[1, 0, 2, 3, 4])
    with pytest.raises(SystemExit):
        msp.state_identity(spec, 5)


def test_without_names_explicit_order_numbers_the_states(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, centers=np.ones((5, 4)))
    ident = msp.state_identity({"templates": str(path), "order": [1, 2, 0, 3, 4]}, 5)
    assert ident["names"] == ["S3", "S1", "S2", "S4", "S5"] and ident["source"] == "explicit order"


def test_differences_are_paired_within_subject():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 2, 3, 10))  # subjects × conditions × channels × times
    spec = {"conditions": {"GO": "Go", "NoGO": "NoGo"}, "differences": [["NoGO", "GO"]]}
    meta = {"ids": {"TD": [f"s{i}" for i in range(6)]}}
    out_spec, out, out_meta = ep.paired_differences(spec, {"TD": x}, meta)
    assert out_spec["conditions"]["NoGO__minus__GO"] == "NoGo − Go"
    np.testing.assert_allclose(out["TD"][:, 2], x[:, 1] - x[:, 0])
    assert out_meta["derived_conditions"] == {"NoGO__minus__GO": ["NoGO", "GO"]}


def test_differences_refuse_unidentified_or_repeated_subjects():
    spec = {"conditions": {"GO": "Go", "NoGO": "NoGo"}, "differences": [["NoGO", "GO"]]}
    with pytest.raises(SystemExit):
        ep.paired_differences(spec, {"TD": np.zeros((3, 2, 1, 4))}, {"ids": {"TD": ["a", "a", "b"]}})
