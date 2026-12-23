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


@pytest.fixture(scope="module")
def table(sixty):
    data, group = sixty
    rows = [(p, group[p], c, ev) for p, has in data.items() for c, ev in has.items()]
    return pd.DataFrame(rows, columns=["subject", "group", "condition", "evoked"])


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


def half_height(x, within=False):
    """95% interval of condition × person × sample, counted by hand."""
    if within:  # Cousineau 2005, with the factor of Morey 2008 for two levels
        x = (x - x.mean(axis=0)) * np.sqrt(2)
    n = x.shape[1]
    return x.std(axis=1, ddof=1) / np.sqrt(n) * student_t.ppf(0.975, n - 1)


@pytest.mark.parametrize("within", [None, "condition"])
def test_a_panel_per_group_shows_means_and_errors_as_counted_by_hand(sixty, table, within):
    d = bp.erp.waveform(table, picks="Pz", hue="condition", split="group", band="ci95", within=within)
    panels = [ax for ax in d.fig.axes if bands(ax)]
    assert len(panels) == 3
    for ax, name in zip(panels, SIZES):
        x = np.stack([cube(*sixty, name, c) for c in ("Target", "Standard")])
        for shown, mean in zip(curves(ax, x.shape[2]), x.mean(axis=1), strict=True):
            assert np.allclose(shown, mean)
        for shown, right in zip(bands(ax), half_height(x, bool(within)), strict=True):
            assert np.allclose(np.sort(shown), np.sort(right), atol=1e-6)
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption() and "Every person counts once" in d.caption()
    assert ("within subjects" in d.caption()) == bool(within)


def test_groups_in_one_panel(sixty, table):
    d = bp.erp.waveform(table, picks="Pz", hue="group", condition="Target", band="ci95")
    for shown, name in zip(bands(d.ax), SIZES, strict=True):
        right = half_height(cube(*sixty, name, "Target")[None])[0]
        assert np.allclose(np.sort(shown), np.sort(right), atol=1e-6)
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption() and "within" not in d.caption()


def test_no_error_bands_unless_asked(table):
    assert not bands(bp.erp.waveform(table, picks="Pz", hue="group", condition="Target").ax)


def test_the_order_of_rows_and_channels_changes_nothing(table):
    mixed = table.sample(frac=1, random_state=1).reset_index(drop=True)
    mixed.at[0, "evoked"] = mixed.at[0, "evoked"].copy().reorder_channels(CHANNELS[::-1])
    how = {"picks": ["Pz", "Cz"], "hue": "condition", "split": "group", "within": "condition", "band": "ci95"}
    order = {"group": list(SIZES), "condition": ["Target", "Standard"]}
    figures = [bp.erp.waveform(t, **how, **order) for t in (table, mixed)]
    for a, b in zip(*(f.fig.axes for f in figures), strict=True):
        assert np.allclose(bands(a), bands(b)) and np.allclose(curves(a, 70), curves(b, 70))


def test_a_column_chooses_rows_and_their_order(table):
    panel = bp.topo.topomap.panel(table, window=WINDOW, split="group", group=["AD", "HC"], condition="Target")
    assert panel.names == ["AD", "HC"]
    with pytest.raises(ValueError, match=r"group='Controls': the table has \['HC', 'MCI', 'AD'\]"):
        bp.erp.waveform(table, picks="Pz", hue="condition", group="Controls")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"hue": "group"}, r"condition has 2 values \(Target, Standard\).*hue='condition'.*condition='Target'"),
        ({"hue": "condition"}, r"group has 3 values \(HC, MCI, AD\).*split='group'"),
        ({"hue": "sex"}, "hue='sex': name a column"),
        ({"hue": "condition", "split": "group", "within": "group"}, "nobody has several values"),
        ({"hue": "group", "condition": "Target", "within": "condition"}, "must also be in hue= or split="),
        ({"hue": "group", "condition": "Target", "stat_test": "fdr"}, "stat_test"),
    ],
)
def test_what_the_figure_would_hide_is_refused(table, options, message):
    with pytest.raises(ValueError, match=message):
        bp.erp.waveform(table, picks="Pz", **options)


def test_who_lacks_a_condition(table):
    fewer = table.drop(table.index[(table.subject == "sub-60") & (table.condition == "Standard")])
    how = {"picks": "Pz", "hue": "condition", "split": "group"}
    said = bp.erp.waveform(fewer, **how).caption()  # ordinary means keep them
    assert "18 (Target, AD)" in said and "17 (Standard, AD)" in said and "Left out" not in said
    said = bp.erp.waveform(fewer, within="condition", band="ci95", **how).caption()
    assert "17 (AD)" in said and "Left out (no Standard): sub-60." in said
    gap = bp.difference(fewer, condition=("Target", "Standard"))
    said = bp.erp.waveform(gap, picks="Pz", hue="group").caption()
    assert "17 (AD)" in said and "Left out (no Standard): sub-60." in said


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda ev: ev.drop_channels(["Oz"]), "sub-07, Target/HC: no channel Oz"),
        (lambda ev: ev.resample(50), "sub-07, Target/HC: 50 Hz"),
        (lambda ev: ev.info.update(bads=["C3"]) or ev, "sub-07, Target/HC: bad channel C3"),
    ],
)
def test_who_differs_is_named(table, change, message):
    odd = table.copy()
    i = odd.index[(odd.subject == "sub-07") & (odd.condition == "Target")][0]
    odd.at[i, "evoked"] = change(odd.at[i, "evoked"].copy())
    with pytest.raises(ValueError, match=message):
        bp.topo.topomap(odd, window=WINDOW, split=("condition", "group"))


def test_a_channel_that_is_not_shown_does_not_matter(table):
    odd = table.copy()
    odd.at[12, "evoked"] = odd.at[12, "evoked"].copy().drop_channels(["Oz"])
    assert "22 (HC)" in bp.erp.waveform(odd, picks="Pz", hue="condition", split="group").caption()


def test_maps_show_the_mean_over_people(sixty, table):
    times = table.evoked[0].times
    inside = (times >= WINDOW[0] - 1e-9) & (times <= WINDOW[1] + 1e-9)
    panel = bp.topo.topomap.panel(table, window=WINDOW, split="group", condition="Target")
    assert panel.names == list(SIZES)
    for shown, name in zip(panel.maps, SIZES, strict=True):
        assert shown[2] == pytest.approx(cube(*sixty, name, "Target")[:, inside].mean())
    d = bp.topo.topomap(table, window=WINDOW, split=("group", "condition"))
    said = " ".join(t.get_text() for t in d.fig.findobj(matplotlib.text.Text))
    assert all(name in said for name in [*SIZES, "Target", "Standard"])
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption()


def test_differences_within_people(sixty, table):
    gap = bp.difference(table, condition=("Target", "Standard"))
    assert list(gap.columns) == list(table.columns) and len(gap) == 60
    d = bp.erp.waveform(gap, picks="Pz", hue="group", band="ci95")
    for curve, band, name in zip(curves(d.ax, 70), bands(d.ax), SIZES, strict=True):
        x = cube(*sixty, name, "Target") - cube(*sixty, name, "Standard")
        assert np.allclose(curve, x.mean(axis=0))
        assert np.allclose(np.sort(band), np.sort(half_height(x[None])[0]), atol=1e-6)
    assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption()
    with pytest.raises(ValueError, match="Nobody has both 'HC' and 'AD'"):
        bp.difference(table, group=("HC", "AD"))
    with pytest.raises(TypeError, match="one column and two of its values"):
        bp.difference(table, condition="Target")


def test_every_figure_of_averages_takes_the_table(table, tmp_path):
    one, two = {"condition": "Target"}, {"hue": "condition", "split": "group"}
    gap = bp.difference(table, condition=("Target", "Standard"))
    drawn = {
        "waveform": bp.erp.waveform(table, picks="Pz", **two),
        "gfp": bp.erp.gfp(table, hue="group", **one),
        "maps": bp.topo.topomap(table, window=WINDOW, split="group", **one),
        "butterfly": bp.erp.butterfly(table, split="group", **one),
        "waveform_topomap": bp.erp.waveform_topomap(table, picks="Pz", window=WINDOW, **two),
        "compose": bp.compose(
            [
                bp.erp.waveform.panel(table, picks="Pz", hue="group", **one),
                bp.topo.topomap.panel(table, window=WINDOW, split="group", **one),
            ],
            [bp.erp.waveform.panel(gap, picks="Pz", hue="group")],
        ),
    }
    for name, d in drawn.items():
        d.save(tmp_path / f"{name}.png")
        assert "n = 22 (HC); 20 (MCI); 18 (AD)" in d.caption(), name
    with pytest.raises(TypeError, match="erpimage does not take a table of averages"):
        bp.erp.erpimage(table)


def test_averages_in_memory_need_no_table(sixty, table):
    data, group = sixty
    names = [(g, c) for g in SIZES for c in ("Target", "Standard")]
    by_name = {f"{g}/{c}": [data[p][c] for p in data if group[p] == g] for g, c in names}
    old = bp.erp.waveform(by_name, picks="Pz", split=0, band="ci95")
    new = bp.erp.waveform(table, picks="Pz", hue="condition", split="group", band="ci95")
    for a, b in zip(old.fig.axes, new.fig.axes, strict=True):
        assert np.allclose(curves(a, 70), curves(b, 70)) and np.allclose(bands(a), bands(b))
    with pytest.raises(TypeError, match="hue= names a column"):
        bp.erp.waveform(by_name, picks="Pz", hue="group")


# ---------------------------------------------------------------- reading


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


def sizes(t):
    return t.drop_duplicates("subject").groupby("group", sort=False).size().to_dict()


def test_three_ways_to_give_the_groups_give_one_table(tmp_path, capsys):
    group = write(tmp_path / "flat", FEW)
    write(tmp_path / "each", FEW, lambda g, i, n: f"{g}/sub-{i:02d}")
    people = pd.DataFrame({"participant_id": list(group), "group": list(group.values())})
    people.to_csv(tmp_path / "participants.tsv", sep="\t", index=False)
    people.to_csv(tmp_path / "participants.csv", index=False)
    given = [
        {"HC": range(1, 5), "MCI": range(5, 8), "AD": ["sub-08", "09", 10]},
        people,
        tmp_path / "participants.tsv",
        tmp_path / "participants.csv",
    ]
    tables = [bp.read_evokeds(tmp_path / "flat", groups=g) for g in given]
    assert "HC 4, MCI 3, AD 3; condition: Target, Standard" in capsys.readouterr().out
    by_path = bp.read_evokeds(f"{tmp_path}/each/{{group}}/{{subject}}-ave.fif")
    tables.append(by_path.sort_values("subject", kind="stable").reset_index(drop=True))
    for t in tables:
        assert list(t.columns) == ["subject", "group", "condition", "evoked"]
        assert t.drop(columns="evoked").equals(tables[0].drop(columns="evoked"))
        assert all(np.array_equal(a.data, b.data) for a, b in zip(t.evoked, tables[0].evoked, strict=True))


def test_an_excel_file_of_people(tmp_path):
    pytest.importorskip("openpyxl")
    group = write(tmp_path, FEW)
    pd.DataFrame({"id": list(group), "group": list(group.values())}).to_excel(tmp_path / "people.xlsx", index=False)
    assert sizes(bp.read_evokeds(tmp_path, groups=tmp_path / "people.xlsx")) == FEW


def test_the_table_of_people_keeps_its_columns(tmp_path):
    write(tmp_path, FEW)
    people = pd.DataFrame({"id": range(1, 11), "age": range(30, 40), "group": ["a", "b"] * 5})
    t = bp.read_evokeds(tmp_path, groups=people)
    assert list(t.columns) == ["subject", "age", "group", "condition", "evoked"]
    assert t.age[t.subject == "sub-03"].tolist() == [32, 32]
    assert "n = 5 (a); 5 (b)" in bp.erp.waveform(t, picks="Pz", hue="group", condition="Target").caption()


@pytest.mark.parametrize(
    "groups, exclude, message",
    [
        ({"HC": [1, 2]}, (), "In no group: sub-03, sub-04"),
        ({"HC": [1, 2, 3], "AD": [3, 4]}, (), "twice in groups=: 3 and HC, 3 and AD"),
        ({"HC": [1, 2, 3, 4, 5]}, (), "No file for 5"),
        ({"HC": [1, 2, 3, 4]}, [9], "nobody is called 9"),
        (None, [1, 2, 3, 4], "everybody is excluded"),
        (pd.DataFrame({"who": [1], "group": ["HC"]}), (), "needs a column subject"),
    ],
)
def test_wrong_groups_are_refused_by_name(tmp_path, groups, exclude, message):
    write(tmp_path, {"HC": 4})
    with pytest.raises((ValueError, TypeError), match=message):
        bp.read_evokeds(tmp_path, groups=groups, exclude=exclude)


def test_people_who_are_not_wanted(tmp_path):
    write(tmp_path, FEW)
    t = bp.read_evokeds(tmp_path, groups={"HC": range(1, 5), "AD": range(5, 9)}, exclude=[9, "sub-10"])
    assert sizes(t) == {"HC": 4, "AD": 4}


def test_numbers_that_start_again_in_each_folder(tmp_path, capsys):
    write(tmp_path, FEW, lambda g, i, n: f"{g}/s{n}")
    t = bp.read_evokeds(f"{tmp_path}/{{group}}/{{subject}}-ave.fif")
    assert sizes(t) == {"AD": 3, "HC": 4, "MCI": 3} and "taken as different people" in capsys.readouterr().out


def test_what_the_path_says(tmp_path):
    data, _ = everybody({"HC": 2})
    for session in ("one", "two"):
        (tmp_path / session).mkdir()
        for p, has in data.items():
            for c, ev in has.items():
                ev.save(tmp_path / session / f"{p}_{c}-ave.fif", verbose=False)
    t = bp.read_evokeds(f"{tmp_path}/{{session}}/{{subject}}_{{condition}}-ave.fif")
    assert list(t.columns) == ["subject", "session", "condition", "evoked"] and len(t) == 8
    with pytest.raises(ValueError, match="session has 2 values"):
        bp.erp.waveform(t, picks="Pz", hue="condition")
    with pytest.raises(ValueError, match="sub-01 has 'Standard' twice"):
        bp.read_evokeds(tmp_path)
    with pytest.raises(ValueError, match="must say who it is"):
        bp.read_evokeds(f"{tmp_path}/{{session}}/x-ave.fif")
    with pytest.raises(ValueError, match="No file below .* there is one/sub-01_Standard-ave.fif"):
        bp.read_evokeds(f"{tmp_path}/{{subject}}.fif")


def test_a_folder_per_person(tmp_path):
    write(tmp_path, {"HC": 3}, lambda g, i, n: f"P{n}/erp")
    t = bp.read_evokeds(f"{tmp_path}/{{subject}}/erp-ave.fif")
    assert list(t.subject.unique()) == ["P1", "P2", "P3"] and "group" not in t


def test_epochs_are_averaged_per_event(tmp_path):
    rng = np.random.default_rng(0)
    info = mne.create_info(CHANNELS, 100.0, "eeg")
    for i in (1, 2):
        x = rng.normal(0, 1e-6, (6, len(CHANNELS), 50))
        events = np.c_[np.arange(6), np.zeros(6, int), [1, 2, 1, 2, 1, 2]]
        epochs = mne.EpochsArray(x, info, events, event_id={"Face": 1, "House": 2}, verbose=False)
        epochs.save(tmp_path / f"sub-{i}-epo.fif", verbose=False)
    t = bp.read_evokeds(tmp_path)
    rows = [[p, c] for p in ("sub-1", "sub-2") for c in ("Face", "House")]
    assert t[["subject", "condition"]].values.tolist() == rows


# ---------------------------------------------------------------- loading one recording


def test_load_refuses_a_folder_of_several_people(tmp_path):
    write(tmp_path, {"HC": 12}, lambda g, i, n: f"sub-{i}")
    with pytest.raises(ValueError, match=r"holds 12 recordings .*bp\.read_evokeds"):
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
