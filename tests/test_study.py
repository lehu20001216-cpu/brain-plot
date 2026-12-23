"""Sixty people in three groups: who is who, what the figures show of them, and what is refused by name."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

import brainplot as bp

SIZES = {"HC": 22, "MCI": 20, "AD": 18}
CHANNELS = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
WINDOW = (0.3, 0.4)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def average(rng, level=0.0, peak=3.0, channels=CHANNELS, sfreq=100.0, comment="Target"):
    info = mne.create_info(list(channels), sfreq, "eeg")
    info.set_montage("colin27_1020")
    times = np.arange(-0.1, 0.6, 1 / sfreq)
    wave = level + peak * np.exp(-(((times - 0.35) / 0.08) ** 2))
    return mne.EvokedArray(
        (wave + rng.normal(0, 0.3, (len(channels), len(times)))) * 1e-6, info, tmin=-0.1, comment=comment
    )


def everybody(sizes=SIZES):
    """``{person: {condition: Evoked}}`` and ``{person: group}``; people differ far more than conditions do."""
    rng, data, group, i = np.random.default_rng(0), {}, {}, 0
    for g, (name, n) in enumerate(sizes.items()):
        for _ in range(n):
            i += 1
            level = rng.normal(0, 3)
            data[f"sub-{i:02d}"] = {
                "Target": average(rng, level, 4 + g),
                "Standard": average(rng, level, 2, comment="Standard"),
            }
            group[f"sub-{i:02d}"] = name
    return data, group


@pytest.fixture(scope="module")
def sixty():
    return everybody()


def cube(data, group, name, condition, channel="Pz"):
    """People × samples in µV, taken from the input without the library."""
    return np.array(
        [data[p][condition].get_data(picks=channel)[0] * 1e6 for p in data if group[p] == name]  # in the order given
    )


def bands(ax):
    """Half the height of every error band of the panel."""
    out = []
    for band in ax.collections:
        if type(band).__name__ in ("PolyCollection", "FillBetweenPolyCollection"):
            points = band.get_paths()[0].vertices
            x = np.unique(points[:, 0])
            out.append(np.array([np.ptp(points[points[:, 0] == v, 1]) / 2 for v in x]))
    return out


def curves(ax, n):
    return [np.asarray(line.get_ydata()) for line in ax.lines if len(line.get_xdata()) == n]


def test_what_was_read_is_printed(sixty, capsys):
    s = bp.study(*sixty)
    said = capsys.readouterr().out
    assert "60 people, 2 conditions" in said
    assert "group (between people): HC 22, MCI 20, AD 18" in said
    assert "condition (within people): Target, Standard" in said
    assert repr(s) in said


def test_a_panel_per_group_shows_means_and_errors_as_counted_by_hand(sixty):
    data, group = sixty
    d = bp.erp.waveform(bp.study(data, group), picks="Pz", split="group", band="ci95")
    panels = [ax for ax in d.fig.axes if bands(ax)]
    assert len(panels) == 3
    for ax, (name, n) in zip(panels, SIZES.items()):
        x = np.stack([cube(data, group, name, c) for c in ("Target", "Standard")])  # condition, person, sample
        for shown, mean in zip(curves(ax, x.shape[2]), x.mean(axis=1)):
            assert np.allclose(shown, mean)
        own = x - x.mean(axis=0) + x.mean(axis=(0, 1))  # Cousineau 2005, with the factor of Morey 2008 for two levels
        half = own.std(axis=1, ddof=1) / np.sqrt(n) * np.sqrt(2) * student_t.ppf(0.975, n - 1)
        assert len(bands(ax)) == 2
        for shown, right in zip(bands(ax), half):
            assert np.allclose(np.sort(shown), np.sort(right), atol=1e-6)
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption()
    assert "within subjects" in d.caption() and "Every person counts once" in d.caption()


def test_groups_in_one_panel_have_ordinary_errors(sixty):
    data, group = sixty
    d = bp.erp.waveform(bp.study(data, group, conditions=["Target"]), picks="Pz", band="ci95")
    for shown, (name, n) in zip(bands(d.ax), SIZES.items()):
        right = cube(data, group, name, "Target").std(axis=0, ddof=1) / np.sqrt(n) * student_t.ppf(0.975, n - 1)
        assert np.allclose(np.sort(shown), np.sort(right), atol=1e-6)
    assert "within" not in d.caption()


def test_the_order_of_people_and_channels_changes_nothing(sixty):
    data, group = sixty
    mixed = {p: dict(reversed(data[p].items())) for p in sorted(data, key=hash)}
    first = next(iter(mixed))
    mixed[first] = {c: ev.copy().reorder_channels(CHANNELS[::-1]) for c, ev in mixed[first].items()}
    order = dict(groups=list(SIZES), conditions=["Target", "Standard"])
    figures = [
        bp.erp.waveform(bp.study(d, group, **order), picks=["Pz", "Cz"], split="group", band="ci95")
        for d in (data, mixed)
    ]
    for a, b in zip(*(f.fig.axes for f in figures)):
        for x, y in zip(bands(a), bands(b)):
            assert np.allclose(x, y)


def test_who_lacks_a_condition_is_left_out_and_named(sixty):
    data, group = sixty
    fewer = {**data, "sub-60": {"Target": data["sub-60"]["Target"]}}
    s = bp.study(fewer, group)
    assert "no Standard: sub-60" in repr(s)
    d = bp.erp.waveform(s, picks="Pz", split="group", band="ci95")
    assert "17 (AD)" in d.caption() and "Left out (no Standard): sub-60." in d.caption()
    assert "18 (AD)" in bp.erp.waveform(s.only(conditions="Target"), picks="Pz").caption()
    said = bp.erp.waveform(s.only(conditions="Standard"), picks="Pz").caption()
    assert "17 (AD)" in said and "Left out (no Standard): sub-60." in said
    assert "sub-60" not in bp.erp.waveform(s.difference("Target", "Standard").only(groups=["HC"]), picks="Pz").caption()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda ev: ev.drop_channels(["Oz"]), "sub-07, HC/Target: no channel Oz"),
        (lambda ev: ev.resample(50), "sub-07, HC/Target: 50 Hz"),
        (lambda ev: ev.info.update(bads=["C3"]) or ev, "sub-07, HC/Target: bad channel C3"),
    ],
)
def test_who_differs_is_named(sixty, change, message):
    data, group = sixty
    odd = {**data, "sub-07": {**data["sub-07"], "Target": change(data["sub-07"]["Target"].copy())}}
    s = bp.study(odd, group)
    assert "differs: sub-07" in repr(s)
    with pytest.raises(ValueError, match=message) as error:
        bp.topo.topomap(s, window=WINDOW)
    assert "exclude=" in str(error.value)
    d = bp.erp.waveform(bp.study(odd, group, exclude=["sub-07"]), picks="Pz")
    assert "21 (HC)" in d.caption() and "Left out (excluded): sub-07." in d.caption()


def test_a_channel_that_is_not_shown_does_not_matter(sixty):
    data, group = sixty
    odd = {**data, "sub-07": {c: ev.copy().drop_channels(["Oz"]) for c, ev in data["sub-07"].items()}}
    assert "22 (HC)" in bp.erp.waveform(bp.study(odd, group), picks="Pz", split="group").caption()


def test_maps_show_the_mean_over_people(sixty):
    data, group = sixty
    panel = bp.topo.topomap.panel(bp.study(data, group, conditions=["Target"]), window=WINDOW)
    times = data["sub-01"]["Target"].times
    inside = (times >= WINDOW[0] - 1e-9) & (times <= WINDOW[1] + 1e-9)
    assert panel.names == list(SIZES)
    for shown, name in zip(panel.maps, SIZES):
        assert shown[2] == pytest.approx(cube(data, group, name, "Target")[:, inside].mean())


def test_more_than_two_maps_are_compared_with_the_first(sixty):
    panel = bp.topo.topomap.panel(bp.study(*sixty, conditions=["Target"]), window=WINDOW, difference=True)
    assert panel.names == ["HC", "MCI", "AD", "MCI − HC", "AD − HC"]
    assert np.allclose(panel.maps[4], panel.maps[2] - panel.maps[0])


def test_differences_within_people(sixty):
    data, group = sixty
    d = bp.erp.difference(bp.study(data, group), picks="Pz")
    shown = curves(d.ax, 70)
    for curve, name in zip(shown, SIZES):
        x = cube(data, group, name, "Target") - cube(data, group, name, "Standard")
        assert np.allclose(curve, x.mean(axis=0))
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption()


def test_every_figure_of_averages_takes_a_study(sixty, tmp_path):
    s = bp.study(*sixty)
    one = s.only(conditions="Target")
    drawn = {
        "waveform": bp.erp.waveform(s, picks="Pz", split="group"),
        "gfp": bp.erp.gfp(one),
        "maps": bp.topo.topomap(s, window=WINDOW),
        "butterfly": bp.erp.butterfly(one),
        "waveform_topomap": bp.erp.waveform_topomap(s, picks="Pz", window=WINDOW, split="group"),
        "compose": bp.compose(
            [bp.erp.waveform.panel(one, picks="Pz"), bp.topo.topomap.panel(one, window=WINDOW)],
            [bp.erp.waveform.panel(s.difference("Target", "Standard"), picks="Pz")],
        ),
    }
    for name, d in drawn.items():
        d.save(tmp_path / f"{name}.png")
        assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption(), name


def test_what_a_study_cannot_do_is_said(sixty):
    s = bp.study(*sixty)
    with pytest.raises(TypeError, match="erpimage does not take a study"):
        bp.erp.erpimage(s)
    with pytest.raises(ValueError, match="can be split by"):
        bp.erp.waveform(s, picks="Pz", split="sex")
    with pytest.raises(ValueError, match="No group is called 'Controls'"):
        s.only(groups=["Controls"])
    with pytest.raises(ValueError, match="stat_test"):
        bp.erp.waveform(s.only(groups=["HC", "AD"], conditions="Target"), picks="Pz", stat_test="fdr")


def test_conditions_that_differ_between_people():
    data, _ = everybody({"HC": 6})
    apart = {p: {c: has[c]} for (p, has), c in zip(data.items(), ["Target", "Standard"] * 3)}
    s = bp.study(apart)
    assert "condition (between people)" in repr(s)
    d = bp.erp.waveform(s, picks="Pz", band="ci95")
    assert "n = 3 (Target); 3 (Standard)" in d.caption() and "within" not in d.caption()


# ---------------------------------------------------------------- the table of people and the folder


def write(folder, sizes, names=lambda g, i, n: f"sub-{i:02d}"):
    data, group = everybody(sizes)
    count = {}
    for i, (p, has) in enumerate(data.items(), 1):
        g = group[p]
        count[g] = count.get(g, 0) + 1
        path = folder / f"{names(g, i, count[g])}-ave.fif"
        path.parent.mkdir(parents=True, exist_ok=True)
        mne.write_evokeds(path, list(has.values()), verbose=False)
    return group


FEW = {"HC": 4, "MCI": 3, "AD": 3}


def test_a_folder_with_its_table_of_people(tmp_path):
    group = write(tmp_path, FEW)
    table = pd.DataFrame({"participant_id": list(group), "age": 30, "group": list(group.values())})
    table.loc[9, "group"] = "n/a"
    table.to_csv(tmp_path / "participants.tsv", sep="\t", index=False)
    s = bp.study(tmp_path)
    assert "group (between people): HC 4, MCI 3, AD 2" in repr(s) and "sub-10 (no group)" in repr(s)
    assert "Left out (no group): sub-10." in bp.erp.waveform(s, picks="Pz", split="group").caption()


def test_numbers_in_a_table_need_no_zeros_and_no_prefix(tmp_path):
    group = write(tmp_path, FEW)
    table = pd.DataFrame({"id": range(1, 11), "Diagnosis": pd.Categorical(list(group.values()), ["AD", "MCI", "HC"])})
    s = bp.study(tmp_path, table, by="Diagnosis")
    assert "Diagnosis (between people): HC 4, MCI 3, AD 3" in repr(s)
    assert bp.study(tmp_path, table, by="Diagnosis", groups=["AD", "HC"]).groups == ["AD", "HC"]


def test_a_folder_per_group_where_numbers_start_again(tmp_path):
    write(tmp_path, FEW, lambda g, i, n: f"{g}/s{n}")
    s = bp.study(tmp_path)
    assert "10 people" in repr(s) and "taken as different people" in repr(s)
    assert "AD 3, HC 4, MCI 3" in repr(s)


def test_a_folder_per_person_is_no_group(tmp_path):
    write(tmp_path, {"HC": 3}, lambda g, i, n: f"P{n}/erp")
    s = bp.study(tmp_path)
    assert s.people == ["P1", "P2", "P3"] and not s.groups


def test_wrong_tables_are_refused(tmp_path):
    data, group = everybody({"HC": 2, "AD": 2})
    with pytest.raises(ValueError, match="No row in the table of people for sub-04"):
        bp.study(data, {p: g for p, g in group.items() if p != "sub-04"})
    with pytest.raises(ValueError, match="several rows for sub-01"):
        bp.study(data, pd.DataFrame({"participant_id": ["sub-01", "sub-01"], "group": ["HC", "AD"]}))
    with pytest.raises(ValueError, match="needs a column participant_id"):
        bp.study(data, pd.DataFrame({"who": list(group), "group": list(group.values())}))
    write(tmp_path, {"HC": 1}, lambda g, i, n: "ses-1/sub-01")
    write(tmp_path, {"HC": 1}, lambda g, i, n: "ses-2/sub-01")
    with pytest.raises(ValueError, match="sub-01 has 'Target' twice"):
        bp.study(tmp_path)


def test_epochs_are_averaged_per_event(tmp_path):
    rng = np.random.default_rng(0)
    info = mne.create_info(CHANNELS, 100.0, "eeg")
    for i in (1, 2):
        x = rng.normal(0, 1e-6, (6, len(CHANNELS), 50))
        events = np.c_[np.arange(6), np.zeros(6, int), [1, 2, 1, 2, 1, 2]]
        epochs = mne.EpochsArray(x, info, events, event_id={"Face": 1, "House": 2}, verbose=False)
        epochs.save(tmp_path / f"sub-{i}-epo.fif", verbose=False)
    s = bp.study(tmp_path)
    assert s.conditions == ["Face", "House"] and s.people == ["sub-1", "sub-2"]


# ---------------------------------------------------------------- loading one recording


def test_load_refuses_a_folder_of_several_people(tmp_path):
    write(tmp_path, {"HC": 12}, lambda g, i, n: f"sub-{i}")
    with pytest.raises(ValueError, match=r"holds 12 recordings .*bp\.study"):
        bp.load(tmp_path)
    assert "sub-1-ave.fif" in bp.load(tmp_path, subject="sub-1").provenance.source_files[0]


# ---------------------------------------------------------------- tables of values


def values(unique):
    rng = np.random.default_rng(0)
    rows = []
    for g, (name, n) in enumerate(SIZES.items()):
        for i in range(n):
            level = rng.normal(0, 3)
            for c, condition in enumerate(("Target", "Standard")):
                person = f"{name}{i}" if unique else i + 1
                rows.append((person, name, condition, 5 + g + 2 * c + level + rng.normal(0, 0.5)))
    return pd.DataFrame(rows, columns=["id", "group", "condition", "rt"])


def heights(d):
    return sorted(
        round(float(abs(np.diff(s[:, 1])[0])), 6)
        for c in d.ax.collections
        if type(c).__name__ == "LineCollection"
        for s in c.get_segments()
        if len(s) == 2 and s[0, 0] == s[1, 0]
    )


@pytest.mark.parametrize("options", [{"hue": "group", "within": True}, {}])
def test_numbers_that_start_again_are_different_people(options):
    right = bp.behavior.points(values(True), x="condition", y="rt", **options)
    with pytest.warns(UserWarning, match="taken as different people"):
        shown = bp.behavior.points(values(False), x="condition", y="rt", **options)
    assert heights(shown) == heights(right) and heights(right)
    assert re_n(shown) == re_n(right)
    by_hand = bp.behavior.points(values(False), x="condition", y="rt", subject=["group", "id"], **options)
    assert heights(by_hand) == heights(right)


def re_n(d):
    return d.caption().split("n = ")[1]


def test_no_line_joins_two_people():
    target = values(False).query("condition == 'Target'")
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="they are different people. Use points"):
        bp.behavior.paired(target, x="group", y="rt")
    with pytest.raises(ValueError, match="nobody is in two"):
        bp.behavior.paired(target.drop(columns="id"), x="group", y="rt")
