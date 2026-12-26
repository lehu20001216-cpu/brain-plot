"""Data that would give a wrong figure without looking wrong: flat channels, people processed in different ways."""

import warnings

import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp

NAMES = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]


def average(seed, flat=(), highpass=0.1, baseline=(-0.1, 0.0), reference=False):
    info = mne.create_info(NAMES, 100.0, "eeg")
    info.set_montage("biosemi64")
    with info._unlock():
        info["highpass"], info["lowpass"] = highpass, 30.0
        info["custom_ref_applied"] = mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_ON if reference else 0
    data = np.random.default_rng(seed).normal(size=(8, 60)) * 1e-6
    data[[NAMES.index(c) for c in flat]] = 0.0
    evoked = mne.EvokedArray(data, info, tmin=-0.1)
    evoked.baseline = baseline
    return evoked


def table(**odd):
    """Four people, two conditions; ``odd`` changes the average of s3 in condition B."""
    rows = [
        {"subject": f"s{p}", "condition": c, "evoked": average(10 * p + i, **(odd if (p, c) == (3, "B") else {}))}
        for p in range(1, 5)
        for i, c in enumerate("AB")
    ]
    return pd.DataFrame(rows)


def heard(draw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shown = draw()
    return [str(w.message) for w in caught if "flat" in str(w.message) or "not the same" in str(w.message)], shown


@pytest.mark.parametrize(
    "odd,words",
    [
        ({"highpass": 1.0}, "high-pass filter is not the same in all averages: 0.1 Hz, but s3, B: 1 Hz."),
        ({"baseline": None}, "baseline is not the same in all averages: -100 to 0 ms, but s3, B: none."),
        ({"reference": True}, "reference is not the same in all averages: as recorded, but s3, B: set in MNE."),
        ({"flat": ["Pz"]}, "Pz is flat in s3, B: the reference, or a dead electrode to interpolate."),
    ],
)
@pytest.mark.parametrize(
    "draw",
    [
        lambda t: bp.erp.waveform(t, picks="Pz"),
        lambda t: bp.topo.topomap(t, windows=(0.1, 0.2)),
        lambda t: bp.erp.waveform_topomap(t, picks="Pz", windows=(0.1, 0.2)),
    ],
    ids=["waveform", "maps", "both"],
)
def test_the_person_is_named_once_and_in_the_caption(draw, odd, words):
    said, shown = heard(lambda: draw(table(**odd)))
    assert len(said) == 1 and words in said[0]
    assert words in shown.caption()


def test_the_second_condition_of_a_difference_is_checked():
    said, shown = heard(lambda: bp.erp.difference(table(highpass=1.0), picks="Pz"))
    assert len(said) == 1 and "s3, B: 1 Hz" in said[0] and said[0] in shown.caption()


@pytest.mark.parametrize(
    "draw",
    [
        lambda d: bp.erp.waveform(d, picks="Pz"),
        lambda d: bp.topo.topomap(d, windows=(0.1, 0.2)),
        lambda d: bp.erp.waveform_topomap(d, picks="Pz", windows=(0.1, 0.2)),
        lambda d: bp.compose([bp.erp.waveform.panel(d, picks="Pz"), bp.erp.waveform.panel(d, picks="Pz")]),
    ],
    ids=["waveform", "maps", "both", "compose"],
)
def test_lists_are_checked_too(draw):
    data = {"A": [average(1), average(2)], "B": [average(3), average(4, highpass=1.0)]}
    said, _ = heard(lambda: draw(data))
    assert set(said) == {"The high-pass filter is not the same in all averages: 0.1 Hz, but number 2, B: 1 Hz."}


def test_nothing_is_said_about_good_data_bad_channels_or_channels_not_drawn():
    assert heard(lambda: bp.erp.waveform_topomap(table(), picks="Pz", windows=(0.1, 0.2)))[0] == []
    assert heard(lambda: bp.erp.waveform(table(flat=["Oz"]), picks="Pz"))[0] == []
    marked = average(1, flat=["Oz"])
    marked.info["bads"] = ["Oz"]
    assert heard(lambda: bp.erp.butterfly(marked))[0] == []


def test_channels_flat_in_the_same_averages_share_a_sentence():
    said, _ = heard(lambda: bp.erp.butterfly(average(1, flat=["Oz", "P3"])))
    assert said == ["Oz, P3 are flat: the reference, or a dead electrode to interpolate."]


def test_many_are_counted_not_listed():
    data = table()
    for i in range(len(data)):
        data.at[i, "evoked"] = average(i, flat=["Oz"])
    said, _ = heard(lambda: bp.topo.topomap(data, windows=(0.1, 0.2)))
    assert len(said) == 1 and said[0].startswith("Oz is flat in s1, A") and "and 5 more" in said[0]
