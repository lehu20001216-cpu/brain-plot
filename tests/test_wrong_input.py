"""Data that cannot be drawn are refused by name; no figure is ever drawn from them."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import test_parts_as_drawn as figures

import brainplot as bp

WRONG = {"function": len, "nothing": None, "number": 3.0, "only NaN": np.full((13, 41), np.nan)}

AXIS_FIRST = ("decoding", "psd", "psd fit", "generalization")  # their data are the second argument


class _WithData:
    """``bp`` whose figures get this instead of their data."""

    def __init__(self, data, domain=None):
        self.data, self.domain = data, domain

    def __getattr__(self, name):
        if self.domain is None:
            return _WithData(self.data, getattr(bp, name))
        return lambda first, *rest, **options: getattr(self.domain, name)(self.data, *rest, **options)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "figure, wrong",
    [(f, w) for f in figures.DRAW for w in WRONG if w != "only NaN" or f not in AXIS_FIRST],
)
def test_wrong_data_are_refused_in_a_short_message(figure, wrong, monkeypatch):
    monkeypatch.setattr(figures, "bp", _WithData(WRONG[wrong]))
    with pytest.raises((TypeError, ValueError)) as error:
        figures.DRAW[figure]()
    assert f".{figure.split()[0].split('.')[-1]}" in str(error.value)
    assert len(str(error.value)) < 300


def test_transitions_do_not_run_from_one_person_to_the_next():
    rows = [["S1", "S1", "S2"], ["S1", "S1", "S2"]]
    d = bp.microstate.transitions(rows)
    assert np.allclose(d.ax.images[0].get_array(), [[0.5, 0.5], [0, 0]])
    with pytest.raises(ValueError, match="at least two states in a row"):
        bp.microstate.transitions(["S1"])


def test_broken_electrodes_are_named():
    two = {"A": figures.evoked(), "B": figures.evoked(1.0)}
    two["B"].data[[3, 6]] = np.nan
    for draw in (
        lambda: bp.erp.waveform(two, combine="mean"),
        lambda: bp.topo.topomap(two["B"], times=0.2),
        lambda: bp.topo.topomap(two, windows=(0.1, 0.2)),
        lambda: bp.erp.butterfly(two["B"]),
    ):
        with pytest.raises(ValueError, match="Fz, Cz must be finite.*bads"):
            draw()
    for ev in two.values():
        ev.info["bads"] = ["Fz", "Cz"]
    bp.erp.waveform(two, combine="mean")
    bp.topo.topomap(two, windows=(0.1, 0.2))


def test_a_panel_says_what_is_wrong_with_its_arguments():
    with pytest.raises(TypeError, match=r"tanova\.panel takes 1 argument.*got 2") as error:
        bp.microstate.tanova.panel(np.zeros((9, 900)), np.zeros((9, 900)))
    assert "array(" not in str(error.value)
    with pytest.raises(TypeError, match=r"waveform\.panel\(\.\.\.\), topomap\.panel"):
        bp.erp.waveform_topomap.panel({})
