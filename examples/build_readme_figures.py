"""README figures from ERP CORE (Kappenman et al., 2021; 40 participants; CC BY 4.0): python build_readme_figures.py [name ...]"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brainplot as bp
from brainplot._render._axes import style_colorbar
from brainplot.mosaic import (
    compose_mosaic,
    panel_spec,
    shared_rounded_vlim,
    shared_topo_scale,
    topo_grid_panel_spec,
)
from examples.build_real_eeg_fixture import _fit_microstates_kmeans

OUT_DIR = REPO_ROOT / "docs" / "images"
D = np.load(Path(__file__).resolve().parent / "data" / "erpcore.npz")
CH = [str(c) for c in D["names"]]
MONTAGE = next(
    m for m in ("colin27_1005", "standard_1005") if m in mne.channels.get_builtin_montages()
)  # the name depends on the MNE version
INFO = mne.create_info(CH, 256.0, "eeg").set_montage(MONTAGE)
NAMES = {
    "N170": ("Faces", "Cars"),
    "P3": ("Rare", "Frequent"),
    "N400": ("Unrelated", "Related"),
    "ERN": ("Error", "Correct"),
}
# measurement windows and sites of the original paper
WINDOW = {"N170": (0.11, 0.15), "P3": (0.30, 0.60), "N400": (0.30, 0.50), "ERN": (0.0, 0.10)}
SITE = {"N170": "PO8", "P3": "Pz", "N400": "CPz", "ERN": "FCz"}
SHOWN = {"N170": (-0.1, 0.6), "P3": (-0.2, 0.8), "N400": (-0.2, 0.8), "ERN": (-0.4, 0.4)}


def data(comp: str) -> tuple[np.ndarray, np.ndarray]:
    """Participants x (two conditions) x channels x time in µV, and the times, cut to what is drawn."""
    t = D[f"{comp}_t"]
    k = (t >= SHOWN[comp][0] - 1e-9) & (t <= SHOWN[comp][1] + 1e-9)
    return D[comp][:, :2][..., k] / 100.0, t[k]


def mean_in(x: np.ndarray, t: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    return x[..., (t >= w[0] - 1e-9) & (t <= w[1] + 1e-9)].mean(-1)


def within_ci(x: np.ndarray) -> np.ndarray:
    """95% interval without between-participant offsets (Cousineau-Morey); x: participants x conditions x time."""
    n, c = x.shape[:2]
    y = x - x.mean(1, keepdims=True) + x.mean((0, 1))
    return stats.t.ppf(0.975, n - 1) * y.std(0, ddof=1) / np.sqrt(n) * np.sqrt(c / (c - 1))


def evoked(x: np.ndarray, t: np.ndarray) -> mne.EvokedArray:
    return mne.EvokedArray(x * 1e-6, INFO.copy(), tmin=t[0], verbose="ERROR")


def cluster_sites(comp: str) -> np.ndarray:
    """Channels inside a significant cluster for more than half of the measurement window."""
    return mean_in(D[f"{comp}_sig"].astype(float), D[f"{comp}_tw"], WINDOW[comp]) > 0.5


def wave_panel(comp: str, size: tuple[float, float], **kw):
    x, t = data(comp)
    y = x[:, :, CH.index(SITE[comp])]

    def draw(ax):
        d = bp.erp.plot(
            {n: evoked(g, t) for n, g in zip(NAMES[comp], x.mean(0))},
            picks=[SITE[comp]],
            band=within_ci(y) * 1e-6,
            windows=[(*WINDOW[comp], "")],
            roi_label=False,
            ax=ax,
            compose=True,
        )
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.22 * (hi - lo))
        key(ax, NAMES[comp], [ln.get_color() for ln in ax.lines[:2]], loc="upper left", ncol=2, columnspacing=1.0)
        return d

    return panel_spec(draw, natural_size_mm=size, **kw)


def key(ax, names, colors, **kw):
    """Own legend: the conditions differ from panel to panel."""
    ax.legend(
        [Line2D([], [], color=c, lw=1.2) for c in colors],
        names,
        frameon=True,
        framealpha=1,
        edgecolor="none",
        borderpad=0.15,
        handlelength=1.4,
        borderaxespad=0.1,
        prop=dict(family=ax.yaxis.label.get_family(), size=6),
        **kw,
    )


def head_row(maps, names, vlim, d, cmap=None, masks=None, quantity="µV", **kw):
    def one(v, n, m):
        return lambda ax: bp.topo.plot(
            v,
            info=INFO,
            unit="uV",
            vlim=vlim,
            cmap=cmap,
            mask=m,
            label=n,
            label_loc="below",
            label_size=5.5,
            diameter_mm=d,
            quantity=quantity,
            compose=True,
            ax=ax,
        )

    draw = [one(v, n, m) for v, n, m in zip(maps, names, masks or [None] * len(maps))]
    return topo_grid_panel_spec(draw, nrow=1, ncol=len(maps), diameter_mm=d, **kw)


def example_erp():
    """Four components: the two conditions on top, the difference on the head below."""
    panels, top, low, diff = {}, [], [], {}
    for comp in NAMES:
        x, t = data(comp)
        diff[comp] = mean_in(x[:, 0] - x[:, 1], t, WINDOW[comp]).mean(0)
    vlim, cmap = shared_topo_scale(list(diff.values()), INFO)
    for comp in NAMES:
        w = [round(1000 * s) for s in WINDOW[comp]]
        panels[comp] = wave_panel(comp, (35, 32), title=f"{comp}, {SITE[comp]}")
        panels[f"{comp}_map"] = head_row(
            [diff[comp]],
            [f"{NAMES[comp][0]} − {NAMES[comp][1].lower()}\n{w[0]}–{w[1]} ms"],
            vlim,
            15.0,
            cmap=cmap,
            quantity="Δ µV",
            masks=[cluster_sites(comp)],
            label_panel=False,
        )
        top.append(comp)
        low.append(f"{comp}_map")
    return compose_mosaic([[*top, "."], [*low, "cbar"]], panels)


def example_microstate():
    """Templates from the grand averages, then each condition as global field power cut into states."""
    t = D["N170_t"]
    x = D["N170"][:, :2].mean(0) / 100.0
    k = (t >= 0) & (t <= 0.6)
    centers = _fit_microstates_kmeans(np.concatenate(list(x[..., k]), axis=1), k=4, seed=42)
    first = [np.flatnonzero(np.abs(x.mean(0)[:, k].T @ centers.T).argmax(1) == i).mean() for i in range(4)]
    return bp.microstate.states(
        {n: evoked(g, t) for n, g in zip(NAMES["N170"], x)},
        centers[np.argsort(first)],
        grid=[list(NAMES["N170"])],
        window_ms=(0, 600),
    )


def above_chance(x: np.ndarray) -> np.ndarray:
    """One-sided cluster permutation test against an AUC of 0.5."""
    _, clusters, p, _ = mne.stats.permutation_cluster_1samp_test(
        x - 0.5,
        threshold=stats.t.ppf(0.999, len(x) - 1),
        tail=1,
        n_permutations=1000,
        seed=1,
        out_type="mask",
        verbose="ERROR",
    )
    out = np.zeros(x.shape[1:], bool)
    for c, q in zip(clusters, p):
        out[c] |= q < 0.05
    return out


def example_decoding():
    """Faces or cars: power at the N170 site, decoding over time, and how far a classifier generalises."""
    t, g = D["gen_t"], D["gen"].astype(float)
    k = (t >= -0.1) & (t <= 0.6)
    t, g = t[k], g[:, k][:, :, k]
    diag = np.array([np.diag(s) for s in g])
    tt, ch = D["tfr_t"], CH.index("PO8")
    kt = (tt >= -0.1) & (tt <= 0.5)
    v = np.ceil((g.mean(0).max() - 0.5) * 50) / 50
    return compose_mosaic(
        [["a", "cbar:dB", "b", "c", "cbar:AUC"]],
        {
            "a": panel_spec(
                lambda ax: bp.tfr.plot(
                    D["tfr"][0, ch][:, kt], kind="power", times=tt[kt], freqs=D["tfr_f"], unit="dB", ax=ax, compose=True
                ),
                natural_size_mm=(44, 36),
                title="Faces, PO8",
            ),
            "b": panel_spec(
                lambda ax: bp.decoding.timecourse(
                    t,
                    diag.mean(0),
                    sem=diag.std(0, ddof=1) / np.sqrt(len(diag)),
                    sig_mask=above_chance(diag),
                    chance=0.5,
                    metric="AUC",
                    ax=ax,
                    compose=True,
                ),
                natural_size_mm=(48, 36),
                title="Faces vs cars",
            ),
            "c": panel_spec(
                lambda ax: bp.decoding.generalization(
                    t,
                    g.mean(0),
                    sig_mask=above_chance(g),
                    vlim=(0.5 - v, 0.5 + v),
                    chance=0.5,
                    metric="AUC",
                    ax=ax,
                    compose=True,
                ),
                natural_size_mm=(36, 36),
                title="Generalization",
            ),
        },
    )


def example_animation() -> Path:
    x, t = data("N170")
    both = {n: evoked(g, t) for n, g in zip(NAMES["N170"], x.mean(0))}
    return bp.topo.animate(
        both,
        OUT_DIR / "example-animation.gif",
        picks=["PO8"],
        band=within_ci(x[:, :, CH.index("PO8")]) * 1e-6,
        times=np.arange(0, 0.401, 0.01),
        average=0.01,
    )


def example_look():
    """The layout, colours and map positions of a published figure (docs/images/look-original.png), other data."""
    look = bp.look.read(OUT_DIR / "look-original.png", width_mm=180, name="paper")
    pair = replace(look.style(), colors=look.colors[:2])

    def panel(comp, letter):
        x, t = data(comp)
        y = x[:, :, CH.index(SITE[comp])]
        w = [WINDOW[comp]] if letter != "a" else [(0.08, 0.11), WINDOW[comp]]  # panel a holds two rows of maps
        maps = [m for q in w for m in mean_in(x, t, q).mean(0)]
        v = shared_rounded_vlim(maps, INFO)

        def draw(ax):
            d = bp.erp.plot(
                {n: evoked(g, t) for n, g in zip(NAMES[comp], x.mean(0))},
                picks=[SITE[comp]],
                band=within_ci(y) * 1e-6,
                roi_label=False,
                style=pair,
                ax=ax,
                compose=True,
            )
            for i, (a, m) in enumerate(zip(look.inset_axes(ax, letter), maps)):
                bp.topo.plot(m, info=INFO, unit="uV", vlim=v, ax=a, compose=True)
                a.set_facecolor("none")
                a.text(
                    0.5,
                    -0.02,
                    NAMES[comp][i % 2],
                    transform=a.transAxes,
                    fontsize=5.5,
                    family=ax.yaxis.label.get_family(),
                    ha="center",
                    va="top",
                )
            bar = ax.figure.colorbar(a.images[0], cax=a.inset_axes((1.1, 0.2, 0.09, 0.62)))
            style_colorbar(bar, size=5, vlim=v, label="µV")
            key(ax, NAMES[comp], pair.colors, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
            return d

        return panel_spec(draw, natural_size_mm=look.panels["abc".index(letter)].box[2:], title=f"{comp}, {SITE[comp]}")

    return look.mosaic({k: panel(c, k) for c, k in (("N170", "a"), ("N400", "b"), ("P3", "c"))})


def main(only: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("erp", "microstate", "decoding", "animation", "look"):
        if only and name not in only:
            continue
        made = globals()[f"example_{name}"]()
        out = made if isinstance(made, Path) else OUT_DIR / f"example-{name}.png"
        if made is not out:
            made.save(out, dpi=300)
            plt.close(made.fig)
        print(f"Wrote {out.relative_to(REPO_ROOT)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1:])
