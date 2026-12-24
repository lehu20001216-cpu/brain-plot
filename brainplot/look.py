"""Take the look of a published figure (colours, colour bar, strokes, type size, frame, layout) and draw your own data in it.

    look = bp.look.read("paper_fig3.png", width_mm=180)
    print(look.describe())                      # what was measured, to check against the picture
    look = look.change(colors=("#1f4e9c", "#e8a020"), font="Times New Roman")
    look.save("smith2024.json")

    with bp.look.load("smith2024.json").apply():
        look.mosaic({"a": draw_waveforms, "b": draw_raster}).save("fig3.png")

Everything is measured from pixels, so the values are estimates; what a panel shows is for the reader to decide. Only the
style is taken over, never the data in the picture.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Look", "Panel", "read", "load"]


@dataclass(frozen=True)
class Panel:
    """One block of the picture: ``kind`` is 'topo', 'image' or 'axes'; ``box`` is left, top, width, height in mm.

    ``insets`` are the scalp maps drawn inside a plot, as (left, bottom, width, height) in fractions of its box.
    """

    kind: str
    box: tuple[float, float, float, float]
    nrow: int = 1
    ncol: int = 1
    insets: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class Look:
    """Style and layout of a figure. Lengths are in mm, strokes and type in points."""

    name: str = "look"
    colors: tuple[str, ...] = ()
    cmap: tuple[str, ...] = ()
    cmap_steps: int | None = None
    background: str = "#FFFFFF"
    axes_background: str | None = None
    ink: str = "#1F1F1F"
    spine: str = "#1F1F1F"
    spines: tuple[str, ...] = ("left", "bottom")
    grid: str | None = None
    linewidth: float = 1.0
    axes_linewidth: float = 0.5
    contours: str = "dotted"
    sensors: bool = False
    font: str | None = None
    font_size: float = 7.0
    width_mm: float = 180.0
    panels: tuple[Panel, ...] = field(default_factory=tuple)

    def change(self, **values: Any) -> Look:
        """A copy with some values corrected by hand."""
        return replace(self, **values)

    def colormap(self) -> Any:
        """The colour bar as a Matplotlib colormap, in flat steps when the original has them; None if none was found."""
        if len(self.cmap) < 2:
            return None
        from matplotlib.colors import LinearSegmentedColormap

        return LinearSegmentedColormap.from_list(self.name, self.cmap, N=self.cmap_steps or 256)

    def style(self) -> Any:
        """The look as a brainplot style; what the picture did not show stays at the house value."""
        from ._style import _PRESETS

        base = _PRESETS["brain-paper"]
        cm = self.colormap()
        return replace(
            base,
            colors=self.colors or base.colors,
            cmap=base.cmap if cm is None else cm,
            topo_steps=self.cmap_steps or (base.topo_steps if cm is None else 256),
            facecolor=self.background,
            axes_facecolor=self.axes_background,
            ink=self.ink,
            muted=self.ink,
            spine=self.spine,
            spines=self.spines,
            grid=self.grid is not None,
            guide=self.grid or base.guide,
            topo_contours=self.contours,
            topomap_sensors=self.sensors,
            linewidth=self.linewidth,
            axes_linewidth=self.axes_linewidth,
            font=self.font,
            font_size=self.font_size,
            title_size=self.font_size,
            tick_size=max(self.font_size - 1, 5.0),
            legend_size=max(self.font_size - 1, 5.0),
            panel_label_size=self.font_size + 1,
            mode="fidelity",
        )

    @contextmanager
    def apply(self):
        """Everything drawn inside the block takes this look; the house style is back afterwards."""
        from ._style import theme

        with theme(self.style()) as active:
            yield active

    def layout(self) -> list[list[str]]:
        """The panels as a mosaic: letters in reading order, '.' for empty cells."""
        if not self.panels:
            raise ValueError("This look holds no panels; pass read(..., panels=[(left, top, width, height), ...]).")
        return _grid([p.box for p in self.panels])

    def mosaic(self, draw: Mapping[str, Callable[[Any], Any] | Any], **kwargs: Any) -> Any:
        """Fill the layout: ``draw`` maps each letter to a function of one Axes, or to a ready PanelSpec."""
        from ._compose import PanelSpec, panel_spec
        from ._page import compose_mosaic

        rows = self.layout()
        want = {c for r in rows for c in r} - {"."}
        if set(draw) != want:
            raise ValueError(f"The layout has panels {sorted(want)}; got {sorted(draw)}.")
        size = {"abcdefghijklmnopqrstuvwxyz"[i]: p.box[2:] for i, p in enumerate(self.panels)}
        specs = {k: f if isinstance(f, PanelSpec) else panel_spec(f, natural_size_mm=size[k]) for k, f in draw.items()}
        with self.apply() as style:
            return compose_mosaic(rows, specs, style=style, **kwargs)

    def inset_axes(self, ax: Any, panel: str) -> list[Any]:
        """Axes inside ``ax`` where the picture has scalp maps in this panel, row by row.

        Draw the curves first: the y-axis is then stretched until none of them runs behind a map.
        """
        p = self.panels["abcdefghijklmnopqrstuvwxyz".index(panel)]
        grow = 0.02  # a map leaves a margin around the head
        boxes = [(x - grow * w, y - grow * h, w * (1 + 2 * grow), h * (1 + 2 * grow)) for x, y, w, h in p.insets]
        _make_room(ax, boxes)
        return [ax.inset_axes(b) for b in boxes]

    def save(self, path: Any) -> Path:
        """Write the look as JSON, to use again or to pass on."""
        path = Path(path)
        path.write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False), encoding="utf-8")
        return path

    def describe(self) -> str:
        """The measured values in words."""
        bar = f"{len(self.cmap)} stops, {self.cmap_steps or 'continuous'}" if self.cmap else "none found"
        rows = [
            f"colours     {' '.join(self.colors) or 'none found'}",
            f"colour bar  {bar}: {self.cmap[0]} to {self.cmap[-1]}" if self.cmap else f"colour bar  {bar}",
            f"background  {self.background}, axes {self.axes_background or 'the same'}",
            f"frame       {' '.join(self.spines) or 'none'}, {self.axes_linewidth:g} pt, {self.spine}",
            f"grid        {self.grid or 'none'}",
            f"curves      {self.linewidth:g} pt",
            f"scalp maps  contours {self.contours}, electrodes {'shown' if self.sensors else 'hidden'}",
            f"type        {self.font_size:g} pt, {self.font or 'house font (not recognised from pixels)'}",
        ]
        for i, p in enumerate(self.panels):
            many = f" {p.nrow} x {p.ncol}" if p.nrow * p.ncol > 1 else ""
            rows.append(
                f"panel {'abcdefghijklmnopqrstuvwxyz'[i]}     {p.kind}{many}, {p.box[2]:.0f} x {p.box[3]:.0f} mm"
                + (f", {len(p.insets)} maps inside" if p.insets else "")
            )
        return "\n".join(rows)


def _make_room(ax: Any, boxes: list[tuple[float, float, float, float]], pad: float = 0.03) -> None:
    """Stretch the y-limits until the curves keep clear of boxes given in axes fractions (left, bottom, width, height)."""
    lo, hi = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    if not boxes or hi <= lo:
        return
    xs, ys = [], []
    for ln in ax.lines:
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(x) > 2:
            xs.append((x - x0) / (x1 - x0))
            ys.append(y)
    for _ in range(4):  # moving one limit shifts the curves under the other boxes
        for bx, by, bw, bh in boxes:
            y = np.concatenate([v[(u > bx - pad) & (u < bx + bw + pad)] for u, v in zip(xs, ys)] or [np.array([])])
            if not len(y):
                continue
            if by + bh / 2 > 0.5:
                hi = max(hi, lo + (y.max() - lo) / max(by - pad, 0.1))
            else:
                top = min(by + bh + pad, 0.9)
                lo = min(lo, (y.min() - top * hi) / (1 - top))
    ax.set_ylim(lo, hi)


def load(path: Any) -> Look:
    """Read a look saved with :meth:`Look.save`."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d["panels"] = tuple(
        Panel(**{**p, "box": tuple(p["box"]), "insets": tuple(map(tuple, p.get("insets", ())))}) for p in d["panels"]
    )
    d.update({k: tuple(d[k]) for k in ("colors", "cmap", "spines")})
    return Look(**d)


# ---------------------------------------------------------------- measuring


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) to CIELAB."""
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _hex(rgb: Any) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(round(float(v))) for v in rgb))


def _main_colour(px: np.ndarray) -> np.ndarray:
    """The most frequent colour, averaged over its neighbours so that compression noise does not shift it."""
    q = (px // 8).astype(int)
    code = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    top = np.bincount(code).argmax()
    centre = px[code == top].mean(0)
    return px[np.abs(px.astype(float) - centre).max(1) < 12].mean(0)


def _parts(mask: np.ndarray) -> list[tuple[slice, slice]]:
    from scipy import ndimage

    return ndimage.find_objects(ndimage.label(mask, structure=np.ones((3, 3)))[0])


def _bars(rgb: np.ndarray, lab: np.ndarray, fg: np.ndarray) -> list[tuple[tuple[slice, slice], np.ndarray]]:
    """Colour bars: long filled boxes whose colour changes along the length and not across it."""
    h, w = fg.shape
    out = []
    solid = fg & (lab[..., 0] > 12)  # a dark outline would tie the bar to its ticks
    pieces = [
        s for s in _parts(solid | (np.hypot(lab[..., 1], lab[..., 2]) > 12)) if 4 < s[1].stop - s[1].start < 0.6 * w
    ]
    joined = []
    for a in pieces:
        for b in pieces:
            for ax in (0, 1):
                o, gap = 1 - ax, b[ax].start - a[ax].stop
                size = a[ax].stop - a[ax].start
                if abs(a[o].start - b[o].start) <= 2 and abs(a[o].stop - b[o].stop) <= 2 and 0 <= gap < 0.35 * size:
                    both = slice(a[ax].start, b[ax].stop)
                    joined.append((both, a[1]) if ax == 0 else (a[0], both))
    for s in joined + pieces:
        dy, dx = s[0].stop - s[0].start, s[1].stop - s[1].start
        long, short = max(dy, dx), min(dy, dx)
        if short < 5 or long < 2.2 * short or long < 0.05 * min(h, w) or short > 0.12 * min(h, w):
            continue
        box, up = lab[s], dy > dx
        box = box if up else box.transpose(1, 0, 2)
        a = max(1, box.shape[1] // 4)
        mid = box[2:-2, a:-a]
        if mid.size == 0 or np.median(mid.std(1).max(-1)) > 3.0:
            continue
        line = np.median(mid, axis=1)
        path = np.linalg.norm(np.diff(line[:: max(1, len(line) // 48)], axis=0), axis=1).sum()
        vivid = np.hypot(line[:, 1], line[:, 2]) > 14
        if (
            path < 45
            or vivid.mean() < 0.5
            or not (vivid[: len(vivid) // 5].any() and vivid[-(len(vivid) // 5) :].any())
        ):
            continue
        px = rgb[s] if up else rgb[s].transpose(1, 0, 2)
        rim = max(3, len(px) // 60)  # the outline of the bar bleeds into both ends
        run = np.median(px[rim:-rim, a:-a], axis=1)
        out.append((s, run[::-1] if up else run))  # low end first
    out.sort(key=lambda b: -len(b[1]))
    keep: list[tuple[tuple[slice, slice], np.ndarray]] = []
    for s, run in out:
        if not any(
            s[0].start < k[0].stop and k[0].start < s[0].stop and s[1].start < k[1].stop and k[1].start < s[1].stop
            for k, _ in keep
        ):
            keep.append((s, run))
    return keep


def _bar_colours(run: np.ndarray) -> tuple[tuple[str, ...], int | None]:
    lab = _lab(run)
    edge = np.linalg.norm(np.diff(lab, axis=0), axis=1)
    flat = edge < 0.6
    jumps = np.flatnonzero(~flat)
    # Anti-aliased borders span two pixels: neighbouring jumps are one step.
    cuts = [] if not len(jumps) else [g[len(g) // 2] for g in np.split(jumps, np.flatnonzero(np.diff(jumps) > 2) + 1)]
    ends = [0, *[c + 1 for c in cuts], len(run)]
    widths = np.diff(ends)
    if flat.mean() > 0.6 and 3 <= len(widths) <= 32 and np.median(widths) >= 3:
        keep = [(a, b) for a, b in zip(ends[:-1], ends[1:]) if b - a >= 0.5 * np.median(widths)]
        return tuple(_hex(np.median(run[a:b], axis=0)) for a, b in keep), len(keep)
    at = np.linspace(0, len(run) - 1, 33).round().astype(int)
    return tuple(_hex(run[max(0, i - 1) : i + 2].mean(0)) for i in at), None


def _series(rgb: np.ndarray, lab: np.ndarray, free: np.ndarray, most: int) -> list[np.ndarray]:
    """Colours of curves, bars and fills, the most used first; blends along edges count for the colour they come from."""
    from scipy import ndimage

    pick = free & (np.hypot(lab[..., 1], lab[..., 2]) > 14)
    if not pick.any():
        return []
    # An anti-aliased pixel differs from its neighbours; the core of a stroke does not.
    rough = ndimage.maximum_filter(lab[..., 0], 3) - ndimage.minimum_filter(lab[..., 0], 3)
    core = pick & (rough < np.quantile(rough[pick], 0.35) + 1e-6)
    core = core if core.sum() > 40 else pick
    p, c = lab[core], rgb[core].astype(float)
    q = np.round(p / 6).astype(int)
    keys, inv, n = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    left, found = np.ones(len(p), bool), []
    for _ in range(4 * most):
        if not left.any():
            break
        cnt = np.bincount(inv[left], minlength=len(keys))
        seed = keys[cnt.argmax()] * 6.0
        near = left & (np.linalg.norm(p - seed, axis=1) < 11)
        if near.sum() < max(12, 0.015 * len(p)):
            break
        found.append((near.sum(), np.median(p[near], axis=0), np.median(c[near], axis=0)))
        left &= np.linalg.norm(p - np.median(p[near], axis=0), axis=1) >= 17
    keep: list[tuple[int, np.ndarray, np.ndarray]] = []
    for size, m, col in sorted(found, key=lambda f: -f[0]):
        # The same hue in a paler tone is the band or the blur of a curve that is already in the list.
        ang = [np.degrees(np.abs(np.angle(complex(*m[1:]) / complex(*k[1][1:])))) for k in keep]
        pale = [a < 25 and m[0] > k[1][0] and np.hypot(*m[1:]) < 0.8 * np.hypot(*k[1][1:]) for a, k in zip(ang, keep)]
        if not any(pale):
            keep.append((size, m, col))
    return [k[2] for k in keep[:most]]


def _strokes(mask: np.ndarray) -> float:
    """Typical thickness of thin marks in pixels (0 when there are none)."""
    from scipy import ndimage

    if mask.sum() < 30:
        return 0.0
    d = ndimage.distance_transform_edt(np.pad(mask, 1))
    ridge = d[(d == ndimage.maximum_filter(d, 3)) & (d > 0)]
    return float(2 * np.median(ridge) - 0.5)


def _lines(dark: np.ndarray, least: float) -> list[tuple[int, int, int, int]]:
    """Straight horizontal strokes that are dark over at least ``least`` pixels: (first row, last row, start, end)."""
    rows = np.flatnonzero(dark.sum(1) >= least)
    out = []
    for g in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else []:
        x = np.flatnonzero(dark[g[len(g) // 2]])
        out.append((int(g[0]), int(g[-1]), int(x[0]), int(x[-1]) + 1))
    return out


def _grid(boxes: list[tuple[float, float, float, float]]) -> list[list[str]]:
    """Boxes to mosaic rows. Edges closer than a third of the smallest panel fall on one grid line."""

    def cuts(lo, hi):
        tol = min(h - a for a, h in zip(lo, hi)) / 3
        mids = []
        for v in sorted([*lo, *hi]):
            if not mids or v - mids[-1][-1] > tol:
                mids.append([v])
            else:
                mids[-1].append(v)
        return [float(np.mean(m)) for m in mids]

    x0, y0 = [b[0] for b in boxes], [b[1] for b in boxes]
    x1, y1 = [b[0] + b[2] for b in boxes], [b[1] + b[3] for b in boxes]
    xs, ys = cuts(x0, x1), cuts(y0, y1)
    rows = [["."] * (len(xs) - 1) for _ in range(len(ys) - 1)]
    near = lambda v, g: int(np.argmin(np.abs(np.array(g) - v)))
    for i in range(len(boxes)):
        for r in range(near(y0[i], ys), near(y1[i], ys)):
            for c in range(near(x0[i], xs), near(x1[i], xs)):
                if rows[r][c] != ".":
                    raise ValueError(f"Panels {rows[r][c]} and {'abcdefghijklmnopqrstuvwxyz'[i]} overlap.")
                rows[r][c] = "abcdefghijklmnopqrstuvwxyz"[i]
    rows = [r for r in rows if set(r) != {"."}]
    keep = [c for c in range(len(rows[0])) if any(r[c] != "." for r in rows)]
    rows = [[r[c] for c in keep] for r in rows]
    # Neighbouring columns with the same content are one column.
    cols = [c for c in range(len(keep)) if c == 0 or any(r[c] != r[c - 1] for r in rows)]
    rows = [[r[c] for c in cols] for r in rows]
    return [r for i, r in enumerate(rows) if i == 0 or r != rows[i - 1]]


def _blocks(
    fg: np.ndarray, dark: np.ndarray, colourful: np.ndarray, skip: list[tuple[slice, slice]]
) -> tuple[list[tuple[str, list[int]]], list[list[int]]]:
    """Plots as (kind, [top, bottom, left, right]) and the heads drawn inside plots; text and arrows are left out."""
    h, w = fg.shape
    fg = fg.copy()
    for s in skip:
        fg[max(0, s[0].start - 2) : s[0].stop + 2, max(0, s[1].start - 2) : s[1].stop + 2] = False
    found = []
    for s in _parts(fg):
        dy, dx = s[0].stop - s[0].start, s[1].stop - s[1].start
        if dy < 0.05 * h or dx < 0.04 * w or dy < 24 or dx < 24:
            continue
        m, c, d = fg[s], colourful[s], dark[s]
        k = max(2, min(dy, dx) // 10)
        corner = np.mean([m[:k, :k].mean(), m[:k, -k:].mean(), m[-k:, :k].mean(), m[-k:, -k:].mean()])
        ruled = d.sum(1).max() > 0.6 * dx or d.sum(0).max() > 0.6 * dy
        if corner < 0.3 and 0.75 < dx / dy < 1.4 and not (d.sum(1).max() > 0.6 * dx and d.sum(0).max() > 0.6 * dy):
            kind = "topo"
        elif c.mean() > 0.6:
            kind = "image"
        elif ruled:
            kind = "axes"
        else:
            continue
        found.append((kind, [s[0].start, s[0].stop, s[1].start, s[1].stop]))
    found.sort(key=lambda f: -(f[1][1] - f[1][0]) * (f[1][3] - f[1][2]))
    keep: list[tuple[str, list[int]]] = []
    inside: list[list[int]] = []
    for kind, b in found:
        over = lambda o: max(0, min(b[1], o[1]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[2], o[2]))
        host = [k for k, o in keep if over(o) > 0.7 * (b[1] - b[0]) * (b[3] - b[2])]
        if not host:
            keep.append((kind, b))
        elif kind == "topo" and host[0] == "axes":
            inside.append(b)
    return keep, inside


def _merge_heads(blocks: list[tuple[str, list[int]]]) -> list[tuple[str, list[int], int, int]]:
    """Heads of one size that stand side by side form one panel."""
    heads = [b for k, b in blocks if k == "topo"]
    out = [(k, b, 1, 1) for k, b in blocks if k != "topo"]
    while heads:
        group = [heads.pop(0)]
        grown = True
        while grown:
            grown = False
            for o in list(heads):
                for g in group:
                    d = g[1] - g[0]
                    gap_x = max(o[2], g[2]) - min(o[3], g[3])
                    gap_y = max(o[0], g[0]) - min(o[1], g[1])
                    alike = abs((o[1] - o[0]) - d) < 0.2 * d
                    if alike and ((gap_x < 0.9 * d and gap_y < 0) or (gap_y < 0.9 * d and gap_x < 0)):
                        group.append(o)
                        heads.remove(o)
                        grown = True
                        break
        d = np.mean([g[1] - g[0] for g in group])
        rows = len(np.unique(np.round([(g[0] + g[1]) / 2 / d for g in group])))
        b = [min(g[0] for g in group), max(g[1] for g in group), min(g[2] for g in group), max(g[3] for g in group)]
        out.append(("topo", b, rows, -(-len(group) // rows)))
    return out


def _head_marks(lab: np.ndarray, heads: list[list[int]]) -> tuple[str, bool]:
    """Whether the scalp maps carry contour lines and electrode dots."""
    lines, dots = [], []
    for y0, y1, x0, x1 in heads:
        dy, dx = y1 - y0, x1 - x0
        box = lab[y0 + dy // 4 : y1 - dy // 5, x0 + dx // 5 : x1 - dx // 5]
        black = (box[..., 0] < 32) & (np.hypot(box[..., 1], box[..., 2]) < 22)
        span = [max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in _parts(black)]
        lines.append(sum(v > 0.2 * dx for v in span))
        dots.append(sum(v <= 0.06 * dx for v in span))
    if not heads:
        return "dotted", False
    return "solid" if np.median(lines) >= 1 else "none", bool(np.median(dots) >= 8)


def read(
    image: Any,
    *,
    width_mm: float = 180.0,
    name: str | None = None,
    crop: tuple[int, int, int, int] | None = None,
    panels: Any = None,
    n_colors: int = 6,
) -> Look:
    """Measure the look of a figure.

    ``image`` is a path, a PIL image or an RGB array. ``width_mm`` is the printed width, which turns pixels into points
    and millimetres. ``crop`` (left, top, right, bottom in pixels) keeps one part. ``panels`` lists the plots as
    ``(left, top, width, height)`` in pixels of the cropped picture when the automatic boxes are wrong.
    """
    from PIL import Image

    if isinstance(image, (str, Path)):
        name = name or Path(image).stem
        with Image.open(image) as im:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    else:
        im = image.convert("RGB") if hasattr(image, "convert") else Image.fromarray(np.asarray(image)[..., :3])
    if crop is not None:
        im = im.crop(crop)
    if min(im.size) < 80:
        raise ValueError(f"The picture is only {im.size[0]} x {im.size[1]} pixels; use a larger copy.")
    if width_mm <= 0:
        raise ValueError("width_mm must be positive.")
    scale = 1.0
    if max(im.size) > 2400:
        scale = 2400 / max(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    mm = width_mm / w
    pt = mm / 25.4 * 72
    lab = _lab(rgb)

    bg = _main_colour(np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3)]))
    fg = np.linalg.norm(lab - _lab(bg), axis=-1) > 9
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    dark = fg & (chroma < 14)
    ink_px = rgb[dark & (lab[..., 0] < (lab[..., 0][dark].min() + 18 if dark.any() else 0))]
    ink = _main_colour(ink_px) if len(ink_px) else np.array([31, 31, 31])
    ink_l = _lab(ink)[0]

    bars = _bars(rgb, lab, fg)
    cmap, steps = _bar_colours(bars[0][1]) if bars else ((), None)
    blocks, inside_maps = _blocks(fg, dark, chroma > 10, [b[0] for b in bars])

    # Frame, grid and tick lines: straight neutral strokes at least a fifth of a plot long.
    axes = [b for k, b in blocks if k != "topo"]
    sides: dict[str, int] = dict.fromkeys(("left", "bottom", "top", "right"), 0)
    thick, spine_px, grid_px, inner = [], [], [], []
    for y0, y1, x0, x1 in axes:
        sub, light = dark[y0:y1, x0:x1], lab[y0:y1, x0:x1, 0]
        rows, cols = _lines(sub, 0.6 * (x1 - x0)), _lines(sub.T, 0.6 * (y1 - y0))
        for lines, lum, n, (lo, hi), at in (
            (rows, light, y1 - y0, ("top", "bottom"), lambda ln: (slice(ln[0], ln[1] + 1), slice(ln[2], ln[3]))),
            (cols, light, x1 - x0, ("left", "right"), lambda ln: (slice(ln[2], ln[3]), slice(ln[0], ln[1] + 1))),
        ):
            for ln in lines:
                where = at(ln)
                across = 0 if lines is rows else 1
                deep = np.expand_dims(lum[where].argmin(across), across)  # the darkest pixel across the stroke
                strong = np.median(np.take_along_axis(lum[where], deep, across)) < ink_l + 48
                pos = (ln[0] + ln[1]) / 2 / n
                px = np.take_along_axis(rgb[y0:y1, x0:x1][where], deep[..., None], across).reshape(-1, 3)
                if strong and (pos < 0.12 or pos > 0.85):
                    sides[lo if pos < 0.5 else hi] += 1
                    thick.append(ln[1] - ln[0] + 1)
                    spine_px.append(px)
                elif not strong and 0.04 < pos < 0.96:
                    grid_px.append(px)
        a, b = max(2, (y1 - y0) // 20), max(2, (x1 - x0) // 20)
        inner.append(rgb[y0 + a : y1 - a, x0 + b : x1 - b].reshape(-1, 3))
    n_ax = max(1, sum(k == "axes" for k, _ in blocks))
    spines = (
        tuple(s for s in ("left", "bottom", "top", "right") if sides[s] >= 0.5 * n_ax) if axes else ("left", "bottom")
    )
    boxes = [i for (k, b), i in zip([x for x in blocks if x[0] != "topo"], inner) if k == "axes" and len(i)]
    inside = _main_colour(np.concatenate(boxes)) if boxes else bg

    # Curves: colours outside colour bars, heads and images.
    free = fg.copy()
    for s, _ in bars:
        free[max(0, s[0].start - 3) : s[0].stop + 3, max(0, s[1].start - 3) : s[1].stop + 3] = False
    for k, (y0, y1, x0, x1) in blocks:
        if k != "axes":
            free[y0:y1, x0:x1] = False
    for y0, y1, x0, x1 in inside_maps:
        free[y0:y1, x0:x1] = False
    series = _series(rgb, lab, free, n_colors)
    widths = [_strokes(free & (np.linalg.norm(lab - _lab(c), axis=-1) < 22)) for c in series]
    thin = [v * pt for v in widths if 0 < v * pt < 4]

    heads = [b for k, b in blocks if k == "topo"] + inside_maps
    contours, sensors = _head_marks(lab, heads)

    # Type size from the height of dark glyphs outside the plots.
    glyph = dark & (lab[..., 0] < ink_l + 45)
    for _, (y0, y1, x0, x1) in blocks:
        glyph[y0:y1, x0:x1] = False
    tall = [
        s[0].stop - s[0].start
        for s in _parts(glyph)
        if 1.2 < (s[0].stop - s[0].start) * pt < 14 and 0.4 < (s[1].stop - s[1].start) * pt < 14
    ]
    size = float(np.clip(np.quantile(tall, 0.6) * pt / 0.72, 5, 14)) if len(tall) >= 8 else 7.0

    if panels is not None:
        found = [
            ("axes", [t * scale, (t + hh) * scale, le * scale, (le + ww) * scale], 1, 1) for le, t, ww, hh in panels
        ]
    else:
        found = _merge_heads(blocks)
        rank = lambda b: (round(b[0] / (0.12 * h)), b[2])
        found.sort(key=lambda f: rank(f[1]))
    boxes_mm = []
    for k, b, r, c in found:
        hh, ww = b[1] - b[0], b[3] - b[2]
        own = [m for m in inside_maps if b[0] <= (m[0] + m[1]) / 2 <= b[1] and b[2] <= (m[2] + m[3]) / 2 <= b[3]]
        own.sort(key=lambda m: (round(m[0] / (0.15 * hh)), m[2]))
        where = [((m[2] - b[2]) / ww, (b[1] - m[1]) / hh, (m[3] - m[2]) / ww, (m[1] - m[0]) / hh) for m in own]
        frac = tuple(tuple(round(float(v), 3) for v in q) for q in where) if k == "axes" else ()
        boxes_mm.append(Panel(k, tuple(round(float(v) * mm, 1) for v in (b[2], b[0], ww, hh)), r, c, frac))
    near = float(np.linalg.norm(_lab(inside) - _lab(bg)))
    return Look(
        name=name or "look",
        colors=tuple(_hex(c) for c in series),
        cmap=cmap,
        cmap_steps=steps,
        background=_hex(bg),
        axes_background=None if near < 3 else _hex(inside),
        ink=_hex(ink),
        spine=_hex(_main_colour(np.concatenate(spine_px))) if spine_px else _hex(ink),
        spines=spines,
        contours=contours,
        sensors=sensors,
        grid=_hex(_main_colour(np.concatenate(grid_px))) if len(grid_px) >= 2 * n_ax else None,
        linewidth=round(float(np.median(thin)), 2) if thin else 1.0,
        axes_linewidth=round(float(np.clip(np.median(thick) * pt * 0.8, 0.3, 2.0)), 2) if thick else 0.5,
        font_size=round(size, 1),
        width_mm=float(width_mm),
        panels=tuple(boxes_mm[:26]),
    )
