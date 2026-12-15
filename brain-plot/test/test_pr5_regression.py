"""Regression guards for the local feature migration, using only synthetic inputs."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import erp_plot as ep
import microstate_plot as ms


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
    got = ms.cells_of({**spec, "group_labels": {"Control": "Reference"}}, data, meta)
    assert set(got) == {"A · Reference", "A · Patient"}
    with pytest.raises(SystemExit, match="distinct display name"):
        ms.cells_of({**spec, "group_labels": {"Control": "Patient"}}, data, meta)
    with pytest.raises(SystemExit, match="unknown groups"):
        ms.cells_of({**spec, "group_labels": {"Contorl": "Reference"}}, data, meta)


def test_shortest_first_merge_is_available_without_changing_legacy_runs():
    from brainplot._slide_helpers import _merge_legacy, merge_short

    # Short chronological and shortest-first passes can select different states.
    fit = np.array([[7, 3, 0], [9, 4, 8], [6, 7, 7], [1, 3, 4], [4, 0, 5], [1, 7, 6], [9, 7, 3]])
    labels = fit.argmax(axis=1)
    np.testing.assert_array_equal(_merge_legacy(labels, fit, 3), [1] * 7)
    np.testing.assert_array_equal(merge_short(labels, fit, 3), [2] * 7)
