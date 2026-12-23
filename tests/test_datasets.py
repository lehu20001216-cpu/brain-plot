"""``bp.datasets``: the recorded data of the examples."""

import numpy as np

import brainplot as bp


def test_the_table_and_its_averages_agree():
    table = bp.datasets.n170()
    assert list(table.columns) == ["subject", "sex", "condition", "evoked"]
    assert table.subject.nunique() == 39 and len(table) == 4 * 39
    average = bp.datasets.n170_average()
    assert list(average) == list(table.condition.unique())
    for name, evoked in average.items():
        own = np.mean([ev.data for ev in table.evoked[table.condition == name]], axis=0)
        np.testing.assert_allclose(evoked.data, own, atol=1e-12)


def test_trials_and_steps():
    trials, response_times = bp.datasets.n170_trials()
    assert len(trials) == len(response_times) == 73 and 0.1 < response_times.mean() < 2
    assert len(bp.datasets.n170_speeds()) == 6


def test_a_figure_is_the_same_function_every_time():
    assert bp.erp.waveform is bp.erp.waveform
    assert (bp.erp.waveform.__module__, bp.erp.waveform.__qualname__) == ("brainplot.erp", "waveform")
