"""Structured QA checks, exported artifact verification, and presentation-only auto-repair for brain-plot."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import re
import matplotlib.transforms as mtransforms

from brain_style import get_preset, MM


@dataclass
class QACheck:
    check_id: str
    panel_id: str
    severity: str  # "PASS" | "WARN" | "FAIL"
    observed: str
    expected: str
    fix: str
    status: str  # "ok" | "needs_fix" | "repaired"

    def to_dict(self) -> dict:
        return asdict(self)


def _visible_texts(fig):
    out = [(t, None) for t in fig.texts]
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for item in [ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None), *ax.texts]:
            out.append((item, ax))
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_visible():
                out.append((axis.label, ax))
                lo, hi = sorted(axis.get_view_interval())
                span = max(hi - lo, 1e-12)
                for tick in axis.get_major_ticks():
                    loc = tick.get_loc()
                    if tick.label1.get_visible() and lo - 1e-6 * span <= loc <= hi + 1e-6 * span:
                        out.append((tick.label1, ax))
                    if tick.label2.get_visible() and lo - 1e-6 * span <= loc <= hi + 1e-6 * span:
                        out.append((tick.label2, ax))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            out.extend((lt, ax) for lt in leg.get_texts())
    for leg in getattr(fig, "legends", []):
        if leg.get_visible():
            out.extend((lt, None) for lt in leg.get_texts())
    seen = set()
    uniq = []
    for t, owner in out:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if t.get_visible() and (t.get_text() or "").strip():
            uniq.append((t, owner))
    return uniq


def evaluate_figure(
    fig,
    spec: dict | None = None,
    preset_name: str = "brain-paper",
    png_path: Path | None = None,
    svg_path: Path | None = None,
) -> dict:
    """Run geometric, artifact, and provenance QA checks on a rendered figure."""
    spec = spec or {}
    preset = get_preset(preset_name)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = mtransforms.Bbox.from_bounds(0, 0, fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi)
    checks: list[QACheck] = []

    # 1. Canvas clipping & text overlap across ALL axes (including manual-mm inset/topo axes)
    texts = _visible_texts(fig)
    boxes = []
    clipped = []
    for t, owner in texts:
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        if bb.x0 < fig_box.x0 - 1.5 or bb.x1 > fig_box.x1 + 1.5 or bb.y0 < fig_box.y0 - 1.5 or bb.y1 > fig_box.y1 + 1.5:
            clipped.append(t.get_text().strip()[:32])
        boxes.append((t.get_text().strip()[:32], bb, t, owner))

    if clipped:
        checks.append(
            QACheck(
                check_id="canvas_clip",
                panel_id="figure",
                severity="FAIL",
                observed=f"{len(clipped)} clipped text(s): {clipped[:3]}",
                expected="all text inside figure canvas",
                fix="widen margins or wrap long labels",
                status="needs_fix",
            )
        )
    else:
        checks.append(
            QACheck(
                check_id="canvas_clip",
                panel_id="figure",
                severity="PASS",
                observed="0 clipped texts",
                expected="0 clipped texts",
                fix="none",
                status="ok",
            )
        )

    overlaps = []
    for i in range(len(boxes)):
        name_a, ba, ta, oa = boxes[i]
        for j in range(i + 1, len(boxes)):
            name_b, bb, tb, ob = boxes[j]
            inter = mtransforms.Bbox.intersection(ba, bb)
            if inter is not None and inter.width > 1.5 and inter.height > 1.5:
                # Only exempt diagonal x-tick labels separated along x; never exempt overlapping rotated texts at same anchor
                ra, rb = abs(ta.get_rotation() % 90), abs(tb.get_rotation() % 90)
                if oa is not None and oa is ob and 15 < ra < 75 and 15 < rb < 75:
                    pa, pb = oa.transData.transform(ta.get_position()), ob.transData.transform(tb.get_position())
                    if abs(pa[0] - pb[0]) > 22.0 and abs(pa[1] - pb[1]) < 4.0:
                        continue
                overlaps.append(f"{name_a!r} <-> {name_b!r}")
    if overlaps:
        checks.append(
            QACheck(
                check_id="text_overlap",
                panel_id="figure",
                severity="FAIL",
                observed=f"{len(overlaps)} overlap(s): {overlaps[:3]}",
                expected="0 text overlaps",
                fix="increase wspace/hspace, wrap titles, or relocate legend",
                status="needs_fix",
            )
        )
    else:
        checks.append(
            QACheck(
                check_id="text_overlap",
                panel_id="figure",
                severity="PASS",
                observed="0 text overlaps",
                expected="0 text overlaps",
                fix="none",
                status="ok",
            )
        )

    # 2. Physical size & SVG editable text verification (if artifacts already written)
    w_mm = float(spec.get("width_mm", fig.get_figwidth() / MM))
    h_mm = float(spec.get("height_mm", fig.get_figheight() / MM))
    if h_mm > preset["max_height_mm"] + 0.5:
        checks.append(
            QACheck(
                check_id="canvas_height_limit",
                panel_id="figure",
                severity="WARN",
                observed=f"{h_mm:.1f} mm",
                expected=f"<= {preset['max_height_mm']:.1f} mm ({preset_name})",
                fix="split into multiple figures or reduce rows",
                status="needs_fix",
            )
        )
    if png_path is not None:
        if not Path(png_path).exists():
            checks.append(
                QACheck(
                    check_id="physical_png_size",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {png_path}",
                    expected="exported PNG file",
                    fix="save PNG before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            import matplotlib.image as mpimg

            arr = mpimg.imread(png_path)
            exp_w = round(w_mm * MM * fig.dpi)
            exp_h = round(h_mm * MM * fig.dpi)
            obs_h, obs_w = arr.shape[0], arr.shape[1]
            if abs(obs_w - exp_w) > 4 or abs(obs_h - exp_h) > 4:
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="WARN",
                        observed=f"{obs_w}x{obs_h} px",
                        expected=f"~{exp_w}x{exp_h} px ({w_mm:.1f}x{h_mm:.1f} mm @ {fig.dpi} dpi)",
                        fix="check savefig bbox_inches=None",
                        status="needs_fix",
                    )
                )
            else:
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="PASS",
                        observed=f"{obs_w}x{obs_h} px",
                        expected=f"~{exp_w}x{exp_h} px",
                        fix="none",
                        status="ok",
                    )
                )
    if svg_path is not None:
        if not Path(svg_path).exists():
            checks.append(
                QACheck(
                    check_id="svg_editable_text",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {svg_path}",
                    expected="exported SVG file",
                    fix="save SVG before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            svg_txt = Path(svg_path).read_text(encoding="utf8", errors="ignore")
            has_text = bool(re.search(r"<text\b", svg_txt))
            checks.append(
                QACheck(
                    check_id="svg_editable_text",
                    panel_id="export",
                    severity="PASS" if has_text else "WARN",
                    observed="editable <text> present" if has_text else "no <text> elements found",
                    expected="editable SVG text (svg.fonttype='none')",
                    fix="none" if has_text else "set svg.fonttype='none'",
                    status="ok" if has_text else "needs_fix",
                )
            )

    # 3. Provenance / scientific metadata check (advisory WARN if omitted)
    missing_prov = [k for k in ("claim", "time_locked_to") if not spec.get(k)]
    if missing_prov:
        checks.append(
            QACheck(
                check_id="provenance_metadata",
                panel_id="caption",
                severity="WARN",
                observed=f"missing {missing_prov}",
                expected="claim & time_locked_to documented when applicable",
                fix="add claim / time_locked_to to spec for complete caption",
                status="ok",
            )
        )
    else:
        checks.append(
            QACheck(
                check_id="provenance_metadata",
                panel_id="caption",
                severity="PASS",
                observed="claim and time_locked_to present",
                expected="present",
                fix="none",
                status="ok",
            )
        )

    n_fail = sum(1 for c in checks if c.severity == "FAIL")
    n_warn = sum(1 for c in checks if c.severity == "WARN")
    overall = "FAIL" if n_fail else ("WARN" if n_warn else "PASS")
    return {
        "overall": overall,
        "fail_count": n_fail,
        "warn_count": n_warn,
        "checks": [c.to_dict() for c in checks],
    }


def auto_repair_layout(render_fn, spec: dict, preset_name: str = "brain-paper", max_rounds: int = 3):
    """Run render_fn(layout_overrides) and adjust only presentation spacing/padding if FAILs occur."""
    overrides = {"w_pad": 0.04, "h_pad": 0.04, "wspace": 0.06, "hspace": 0.08}
    repairs = []
    fig = None
    qa = None
    for rnd in range(max_rounds):
        if fig is not None:
            import matplotlib.pyplot as plt

            plt.close(fig)
        fig = render_fn(overrides)
        qa = evaluate_figure(fig, spec=spec, preset_name=preset_name)
        if qa["fail_count"] == 0:
            break
        failed_ids = {c["check_id"] for c in qa["checks"] if c["severity"] == "FAIL"}
        step_actions = []
        if "canvas_clip" in failed_ids or "text_overlap" in failed_ids:
            overrides["w_pad"] = min(0.16, overrides["w_pad"] + 0.03)
            overrides["h_pad"] = min(0.16, overrides["h_pad"] + 0.03)
            overrides["wspace"] = min(0.24, overrides["wspace"] + 0.04)
            overrides["hspace"] = min(0.24, overrides["hspace"] + 0.04)
            step_actions.append("increased constrained layout padding/spacing")
        if not step_actions:
            break
        repairs.append({"round": rnd + 1, "actions": step_actions, "overrides": dict(overrides)})
    qa["repairs_applied"] = repairs
    return fig, qa
