"""Consolidated layout, provenance, state identity, and paired-difference regression tests.

Consolidates test_layout_checks, test_pr5_regression, and test_identity_differences.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import brainplot._spec.erp as ep
import brainplot._spec.microstate as msp
from brainplot._spec.cluster import stretch_notes

NAMES = ["S1-P1N1", "S2-N2", "S3-P3", "S4-NoGO late", "S5-Go late"]


def _save_templates(tmp_path, names):
    path = tmp_path / "t.npz"
    np.savez(path, centers=np.random.default_rng(0).normal(size=(len(names), 4)), state_names=np.array(names))
    return {"templates": str(path)}


# --- Layout checks (missing glyph & stretched raster) ---


def test_missing_glyph_reported():
    fig = plt.figure()
    fig.text(0.1, 0.5, "S5-Go晚期", family="Arial")
    fig.text(0.1, 0.2, "plain ASCII", family="Arial")
    issues = [x for x in ep.layout_issues(fig) if "glyphs missing" in x]
    plt.close(fig)
    assert len(issues) == 1 and "晚期" in issues[0]


def test_stretch_note():
    assert stretch_notes(146, np.arange(568, 800, 2.0))  # 230 ms over 146 mm
    assert not stretch_notes(146, np.arange(0, 1001, 2.0))  # whole epoch


# --- PR5 regression guards (policy sealing, slide bounds, group aliases, shortest-first merge) ---


def test_relative_policy_and_captured_bytes(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"slots": {"A": {"w": 10, "h": 5}}, "fonts": {"min_fig_pt": 8}}))
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"slot": "A", "deck_policy": "policy.json"}))
    spec, slide = ep.slide_setup(ep.read_spec(path), 5)
    assert slide["size_in"] == [10, 5]
    proof = ep.input_proof(spec)
    assert proof[str(policy)] == ep.provenance.digest(policy)
    policy.write_text("{}")
    with pytest.raises(ValueError, match="input changed"):
        ep.provenance.seal(tmp_path / "figure", proof)


@pytest.mark.parametrize(
    "spec",
    [
        {"slide_in": [10, 0]},
        {"slide_in": [10]},
        {"slide_in": [True, 5]},
        {"slide_in": [10, 5], "slot": "A"},
    ],
)
def test_bad_slide_inputs_stop_early(spec):
    with pytest.raises(SystemExit, match="slide"):
        ep.slide_setup(spec, 5)


def test_group_aliases_cannot_drop_a_group():
    data = {"Control": np.zeros((1, 1, 2, 3)), "Patient": np.ones((1, 1, 2, 3))}
    meta = {"ids": {"Control": ["c"], "Patient": ["p"]}}
    spec = {"conditions": {"A": "A"}, "per_group": True}
    got = msp.cells_of({**spec, "group_labels": {"Control": "Reference"}}, data, meta)
    assert set(got) == {"A · Reference", "A · Patient"}
    with pytest.raises(SystemExit, match="distinct display name"):
        msp.cells_of({**spec, "group_labels": {"Control": "Patient"}}, data, meta)
    with pytest.raises(SystemExit, match="unknown groups"):
        msp.cells_of({**spec, "group_labels": {"Contorl": "Reference"}}, data, meta)


def test_shortest_first_merge_is_available_without_changing_legacy_runs():
    from brainplot._slide_helpers import _merge_legacy, merge_short

    # Short chronological and shortest-first passes can select different states.
    fit = np.array([[7, 3, 0], [9, 4, 8], [6, 7, 7], [1, 3, 4], [4, 0, 5], [1, 7, 6], [9, 7, 3]])
    labels = fit.argmax(axis=1)
    np.testing.assert_array_equal(_merge_legacy(labels, fit, 3), [1] * 7)
    np.testing.assert_array_equal(merge_short(labels, fit, 3), [2] * 7)


# --- State identity & paired differences ---


def test_names_and_order_come_from_the_templates_file(tmp_path):
    shuffled = [NAMES[i] for i in (2, 0, 1, 3, 4)]  # file index 0 holds S3-P3
    ident = msp.state_identity(_save_templates(tmp_path, shuffled), 5)
    assert ident["names"] == shuffled
    assert [ident["names"][i] for i in ident["order"]] == NAMES  # positions follow the S numbers
    assert ident["colors"][1] == msp.STATE_COLOURS[0]  # S1 keeps the first house colour wherever it is stored
    assert ident["source"] == "template state_names"


def test_gapped_numbers_keep_their_colour(tmp_path):
    ident = msp.state_identity(_save_templates(tmp_path, NAMES[:3] + ["S5-Go late", "S6-Go very late"]), 5)
    assert [ident["colors"][i] for i in range(5)] == [msp.STATE_COLOURS[n] for n in (0, 1, 2, 4, 5)]


def test_names_reject_duplicates_out_of_range_and_a_conflicting_order(tmp_path):
    for bad in (NAMES[:4] + ["S11-x"], NAMES[:4] + ["S1-P1N1"], NAMES[:4] + ["late"]):
        with pytest.raises(SystemExit):
            msp.state_identity(_save_templates(tmp_path, bad), 5)
    spec = dict(_save_templates(tmp_path, NAMES), order=[1, 0, 2, 3, 4])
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
