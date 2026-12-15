"""Neuroimaging NIfTI & Connectome plotting module for brain-plot V3.

Supports:
  - brain_slice      : NIfTI (.nii/.nii.gz) ortho / axial / sagittal / coronal slices
  - brain_glass      : NIfTI glass brain projection
  - brain_surface    : NIfTI volume projected onto fsaverage5 cortical surface
  - brain_connectome : Node coordinates + connectivity matrix on glass brain

CLI:
    python neuro_map_plot.py plot <spec.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brain_adapters import load_connectivity
from brain_qa import evaluate_figure
from brain_style import MM, get_preset, rc_params
from provenance import format_coordinate_space_line, normalize_coordinate_space


def resolve_neuro_coordinate_space(spec: dict, data_path: Path | None = None) -> dict:
    """Resolve coordinate reference space metadata for neuroimaging panels without requiring nibabel when explicit."""
    ptype = spec.get("type", "brain_slice")
    explicit = spec.get("coordinate_space")
    mesh = spec.get("mesh", "fsaverage5") if ptype == "brain_surface" else spec.get("mesh")
    sform_code = None
    qform_code = None
    if explicit is None and ptype in ("brain_slice", "brain_glass") and data_path is not None:
        name_low = data_path.name.lower()
        if name_low.endswith(".nii.gz") or data_path.suffix.lower() == ".nii":
            try:
                import nibabel as nib

                hdr = nib.load(str(data_path)).header
                sform_code = int(hdr["sform_code"])
                qform_code = int(hdr["qform_code"])
            except Exception:
                pass
    default = "fsaverage5" if ptype == "brain_surface" else "MNI152"
    return normalize_coordinate_space(
        explicit,
        default=default,
        mesh=mesh,
        sform_code=sform_code,
        qform_code=qform_code,
    )


def draw_neuro_map_panel(fig, slot, spec: dict, data_path: Path | None = None):
    """Draw NIfTI slice, glass brain, cortical surface, or glass connectome inside a GridSpec slot."""
    import nibabel as nib
    from nilearn import datasets, plotting, surface

    ptype = spec.get("type", "brain_slice")
    ax = fig.add_subplot(slot)
    ax.set_axis_off()

    cmap = spec.get("cmap", "cold_hot" if ptype != "brain_connectome" else "RdBu_r")
    title = spec.get("title", "")
    colorbar = bool(spec.get("colorbar", True))
    threshold = spec.get("threshold")

    if ptype in ("brain_slice", "brain_glass"):
        if data_path is None:
            raise ValueError(f"{ptype} requires 'data' path to a .nii/.nii.gz volume")
        img = nib.load(str(data_path))
        arr = np.nan_to_num(img.get_fdata(), nan=0.0)
        vmax = float(spec.get("vmax") or (np.percentile(np.abs(arr), 99.5) if np.any(arr != 0) else 1.0))
        if ptype == "brain_slice":
            mode = spec.get("display_mode", "ortho")
            cut_coords = spec.get("cut_coords")
            bg = spec.get("bg_img")
            if bg is None:
                bg = datasets.load_mni152_template(resolution=2)
            plotting.plot_stat_map(
                img,
                bg_img=bg,
                display_mode=mode,
                cut_coords=cut_coords,
                threshold=threshold,
                vmax=vmax,
                cmap=cmap,
                colorbar=colorbar,
                axes=ax,
                figure=fig,
                annotate=bool(spec.get("annotate", True)),
            )
        else:
            mode = spec.get("display_mode", "lyrz")
            plotting.plot_glass_brain(
                img,
                display_mode=mode,
                threshold=threshold,
                vmax=vmax,
                cmap=cmap,
                colorbar=colorbar,
                plot_abs=bool(spec.get("plot_abs", False)),
                axes=ax,
                figure=fig,
            )
    elif ptype == "brain_surface":
        if data_path is None:
            raise ValueError("brain_surface requires 'data' path to a .nii/.nii.gz volume")
        img = nib.load(str(data_path))
        fsavg = datasets.fetch_surf_fsaverage(mesh=spec.get("mesh", "fsaverage5"))
        hemi = spec.get("hemi", "left")
        view = spec.get("view", "lateral")
        surf_mesh = fsavg.pial_left if hemi == "left" else fsavg.pial_right
        infl_mesh = fsavg.infl_left if hemi == "left" else fsavg.infl_right
        bg_map = fsavg.sulc_left if hemi == "left" else fsavg.sulc_right
        tex = surface.vol_to_surf(img, surf_mesh)
        vmax = float(spec.get("vmax") or (np.percentile(np.abs(tex), 99.0) if np.any(tex != 0) else 1.0))
        ax_3d = fig.add_subplot(slot, projection="3d")
        fig.delaxes(ax)
        ax = ax_3d
        plotting.plot_surf_stat_map(
            infl_mesh,
            tex,
            hemi=hemi,
            view=view,
            bg_map=bg_map,
            threshold=threshold,
            vmax=vmax,
            cmap=cmap,
            colorbar=colorbar,
            axes=ax,
            figure=fig,
        )
    elif ptype == "brain_connectome":
        if data_path is None:
            raise ValueError("brain_connectome requires 'data' path to a connectivity matrix")
        conn = load_connectivity(data_path)
        mat = conn["matrix"]
        coords = spec.get("node_coords")
        if coords is None:
            raise ValueError("brain_connectome requires 'node_coords' [[x, y, z], ...]")
        coords_arr = np.asarray(coords, dtype=float)
        if coords_arr.shape != (mat.shape[0], 3):
            raise ValueError(f"node_coords shape {coords_arr.shape} must match matrix ({mat.shape[0]}, 3)")
        edge_thresh = spec.get("edge_threshold", "80%")
        plotting.plot_connectome(
            mat,
            coords_arr,
            node_size=float(spec.get("node_size", 28.0)),
            node_color=spec.get("node_color", "#2B5B84"),
            edge_threshold=edge_thresh,
            edge_cmap=cmap,
            display_mode=spec.get("display_mode", "lyrz"),
            colorbar=colorbar,
            axes=ax,
            figure=fig,
        )
    else:
        raise ValueError(f"Unsupported neuro map type {ptype!r}")

    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    return ax


def plot_neuro_map(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for neuro_map_plot.py."""
    preset = spec.get("preset", "brain-paper")
    p_cfg = get_preset(preset)
    w_mm = float(spec.get("width_mm", p_cfg.get("double_col_mm", p_cfg["width_mm"])))
    h_mm = float(spec.get("height_mm", 75.0))
    data_path = Path(spec["data"]) if "data" in spec else None
    if data_path and base_dir and not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()

    out_stem = Path(spec["out"])
    if base_dir and not out_stem.is_absolute():
        out_stem = (base_dir / out_stem).resolve()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    coord_space = resolve_neuro_coordinate_space(spec, data_path=data_path)

    with plt.rc_context(rc_params(preset)):
        fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=p_cfg["dpi"])
        gs = fig.add_gridspec(1, 1)
        draw_neuro_map_panel(fig, gs[0, 0], spec, data_path=data_path)
        fig.savefig(png_path, dpi=p_cfg["dpi"], bbox_inches="tight")
        fig.savefig(svg_path, bbox_inches="tight")
        qa = evaluate_figure(fig, spec=spec, preset_name=preset, png_path=png_path, svg_path=svg_path)
        plt.close(fig)

    prov = {
        "source": str(data_path) if data_path else None,
        "type": spec.get("type", "brain_slice"),
        "coordinate_space": coord_space,
    }
    rec = {"outputs": {"png": str(png_path), "svg": str(svg_path)}, "provenance": prov, "qa": qa, "spec": spec}
    Path(f"{out_stem}_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf8")
    cap_lines = [
        "## Whole figure",
        f"- Claim: {spec.get('claim', '(not specified)')}",
        f"- Canvas: {w_mm:g} x {h_mm:g} mm ({preset})",
        f"- Coordinate space: {format_coordinate_space_line(coord_space)}",
        f"- Source: {data_path if data_path else '(inline)'}",
    ]
    Path(f"{out_stem}_caption.md").write_text("\n".join(cap_lines) + "\n", encoding="utf8")
    return rec


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "plot":
        print("Usage: python neuro_map_plot.py plot <spec.json>", file=sys.stderr)
        raise SystemExit(2)
    sp = Path(sys.argv[2])
    out = plot_neuro_map(json.loads(sp.read_text(encoding="utf8")), base_dir=sp.parent)
    print(f"wrote {out['outputs']['png']} (QA: {out['qa']['overall']})")
