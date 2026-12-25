"""Figures that said something the data do not."""

import warnings

import numpy as np
import pandas as pd
import pytest
from test_auto_defaults import CROSSED, _table

import brainplot as bp


@pytest.fixture
def values():
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        [
            {"subject": f"{g}{i}", "group": g, "task": k, "snd": s, "rt": 700 + 9 * s + rng.normal(), "acc": 0.9}
            for g in "HL"
            for i in range(6)
            for k in ("Metaphor", "Literal", "Repetition")
            for s in (0, 1)
        ]
    )


@pytest.mark.parametrize("kwargs, said", [({}, True), ({"hue": "snd"}, False)])
def test_a_factor_written_in_numbers_is_named_when_averaged_over(values, capsys, kwargs, said):
    bp.behavior.points(values, y="rt", **kwargs)
    assert ("averaged over: snd" in capsys.readouterr().out) is said


def test_one_number_per_person_and_condition_is_not_averaged_over(values, capsys):
    per_cell = values[values.snd == 0].assign(errors=lambda t: np.arange(len(t)) % 4)
    bp.behavior.points(per_cell, y="rt")
    assert "errors" not in capsys.readouterr().out


def test_ylim_of_a_panel_looks_at_that_panel(values):
    panel, kw = bp.behavior.points.panel, {"x": "task", "split": False}
    upper, lower = panel(values, y="rt", ylim=(500, 1000), **kw), panel(values, y="acc", ylim=(0.7, 1.05), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bp.compose([upper], [lower])


@pytest.mark.parametrize("split", ["group", False])
def test_ylim_still_counts_the_values_it_hides(values, split):
    with pytest.warns(UserWarning, match="outside ylim"):
        bp.behavior.points(values, y="rt", ylim=(600, 700), x="task", split=split)


def test_a_difference_of_crossed_factors_is_refused():
    with pytest.raises(ValueError, match="bp.difference"):
        bp.topo.topomap(_table(CROSSED, ("HC", "AD")), difference=True)


def test_lines_of_an_interaction_stand_on_the_same_places(values):
    d = bp.behavior.interaction(values, x="task", y="rt", hue="snd", split=False)
    lines = [line.get_xdata() for line in d.ax.lines if len(line.get_xdata()) == 3]
    assert len(lines) >= 2 and all(np.allclose(x, [0, 1, 2]) for x in lines)
