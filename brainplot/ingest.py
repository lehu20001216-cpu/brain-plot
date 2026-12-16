"""Universal Multi-Software Analysis Output Reader for ``brainplot``.

Public entrypoint enabling researchers to inspect, load, and plot externally
computed analysis outputs from **Cartool**, **FieldTrip**, **EEGLAB**, and **BESA**
without manual conversion or recomputation::

    from brainplot.ingest import inspect_path, load_analysis, plot_loaded

    report = inspect_path("path/to/export")
    bundle = load_analysis("path/to/export")
    disp = plot_loaded(bundle)
"""

from __future__ import annotations

import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._display import Display
from ._readers.besa import read_besa
from ._readers.cartool import read_cartool
from ._readers.eeglab import read_eeglab
from ._readers.fieldtrip import read_fieldtrip, sniff_fieldtrip_mat
from ._readers.schema import AnalysisBundle, ElectrodeMontage, PhysicalUnits, Provenance
from ._readers.validation import IngestionValidationError

__all__ = [
    "AnalysisBundle",
    "ElectrodeMontage",
    "IngestionValidationError",
    "InspectionReport",
    "PhysicalUnits",
    "Provenance",
    "inspect_path",
    "load_analysis",
    "plot_loaded",
    "read_besa",
    "read_cartool",
    "read_eeglab",
    "read_fieldtrip",
]


@dataclass
class InspectionReport:
    """Structured triage report returned by :func:`inspect_path`."""

    path: str
    software: str
    artifact_type: str
    companion_files: list[str] = field(default_factory=list)
    n_channels: int | None = None
    n_times: int | None = None
    n_freqs: int | None = None
    n_states: int | None = None
    sfreq: float | None = None
    time_range_ms: tuple[float, float] | None = None
    recommended_modules: list[str] = field(default_factory=list)
    recommended_plugins: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "software": self.software,
            "artifact_type": self.artifact_type,
            "companion_files": list(self.companion_files),
            "n_channels": self.n_channels,
            "n_times": self.n_times,
            "n_freqs": self.n_freqs,
            "n_states": self.n_states,
            "sfreq": self.sfreq,
            "time_range_ms": list(self.time_range_ms) if self.time_range_ms is not None else None,
            "recommended_modules": list(self.recommended_modules),
            "recommended_plugins": list(self.recommended_plugins),
            "details": dict(self.details),
        }


def _recommendations_for(artifact_type: str) -> tuple[list[str], list[str]]:
    mapping: dict[str, tuple[list[str], list[str]]] = {
        "waveforms": (["brainplot.erp", "brainplot.topo", "brainplot.microstate"], ["brainplot.ppt"]),
        "epochs": (["brainplot.erp", "brainplot.topo", "brainplot.tfr"], ["brainplot.ppt"]),
        "tfr": (["brainplot.tfr"], ["brainplot.ppt"]),
        "templates": (
            ["brainplot.microstate", "brainplot.topo"],
            ["microstate_approach_gfp", "microstate_approach_share", "brainplot.ppt"],
        ),
        "segmentation": (
            ["brainplot.microstate"],
            ["microstate_approach_gfp", "microstate_approach_share", "brainplot.ppt"],
        ),
        "stats": (["brainplot.stats", "brainplot.topo"], ["brainplot.ppt"]),
        "source": (["brainplot.source"], ["brainplot.ppt"]),
        "montage": (["brainplot.topo"], []),
    }
    return mapping.get(artifact_type, (["brainplot.erp"], []))


def _delegate_legacy_inspect(p: Path) -> InspectionReport:
    """Lazily delegate non-multi-software formats to ``brain-plot/brain_adapters.py``."""
    scripts_dir = Path(__file__).resolve().parents[1] / "brain-plot"
    adapter_path = scripts_dir / "brain_adapters.py"
    raw: dict[str, Any] = {"path": str(p), "detected_kind": "unknown", "recommended_modules": []}
    if adapter_path.is_file():
        added = False
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
            added = True
        try:
            spec = importlib.util.spec_from_file_location("_brainplot_legacy_adapters", adapter_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                raw = mod.inspect_path(p)
        except Exception as exc:
            raw = {"path": str(p), "detected_kind": "unknown", "error": str(exc), "recommended_modules": []}
        finally:
            if added and str(scripts_dir) in sys.path:
                sys.path.remove(str(scripts_dir))

    kind = str(raw.get("detected_kind", "unknown"))
    suf = p.suffix.lower() if p.is_file() else ""
    if suf == ".npz" or kind.endswith("_npz") or kind == "microstate_templates":
        software = "brainplot_npz"
    elif suf in (".fif", ".stc", ".edf", ".bdf", ".vhdr", ".snirf") or kind in (
        "mne_or_neuro_recording",
        "tfr_h5",
        "source_stc",
    ):
        software = "mne"
    elif suf in (".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".sav") or "table" in kind:
        software = "tabular"
    else:
        software = "unknown"

    art_map = {
        "microstate_templates": "templates",
        "tfr_npz": "tfr",
        "tfr_h5": "tfr",
        "psd_npz": "tfr",
        "source_stc": "source",
        "cluster_run": "stats",
        "erp_table": "waveforms",
        "mne_or_neuro_recording": "epochs",
    }
    artifact_type = art_map.get(kind, kind)
    mods = list(raw.get("recommended_modules", []))
    return InspectionReport(
        path=str(p),
        software=software,
        artifact_type=artifact_type,
        recommended_modules=mods,
        recommended_plugins=[],
        details={"legacy_inspect": raw},
    )


def _sniff_text_head(path: Path, n_lines: int = 4) -> list[str]:
    lines: list[str] = []
    with open(path, encoding="utf8", errors="replace") as fh:
        for _ in range(n_lines * 3):
            ln = fh.readline()
            if not ln:
                break
            if ln.strip():
                lines.append(ln.strip())
                if len(lines) >= n_lines:
                    break
    return lines


def _find_companions(p: Path, extensions: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for ext in extensions:
        exact = p.parent / f"{p.stem}{ext}"
        if exact.is_file() and exact != p:
            found.append(str(exact))
        else:
            siblings = [s for s in sorted(p.parent.glob(f"*{ext}")) if s != p]
            if len(siblings) == 1:
                found.append(str(siblings[0]))
    return found


def _inspect_single_file(p: Path) -> InspectionReport:
    suf = p.suffix.lower()

    # --- Cartool ---
    if suf in (".ep", ".eph", ".seg", ".xyz", ".els"):
        head = _sniff_text_head(p, 3)
        companions = _find_companions(p, (".xyz", ".els", ".eph")) if suf in (".ep", ".eph") else []
        n_ch = n_t = n_states = None
        sfreq = None
        if suf == ".eph" and head:
            parts = head[0].split()
            if len(parts) >= 3:
                try:
                    n_ch, n_t, sfreq_raw = int(parts[0]), int(parts[1]), float(parts[2])
                    if sfreq_raw == 0.0:
                        artifact = "templates"
                        n_states = n_t
                        n_t = None
                    else:
                        artifact = "waveforms"
                        sfreq = sfreq_raw
                except ValueError:
                    artifact = "waveforms"
            else:
                artifact = "waveforms"
        elif suf == ".ep":
            artifact = "waveforms"
            if head:
                n_ch = len(head[0].split())
        elif suf == ".seg":
            artifact = "segmentation"
            if head:
                parts = head[0].split()
                if len(parts) >= 3:
                    try:
                        n_states, _, n_t = int(parts[0]), int(parts[1]), int(parts[2])
                    except ValueError:
                        pass
        else:
            artifact = "montage"
            if suf == ".xyz" and head:
                try:
                    n_ch = int(head[0].split()[0])
                except (ValueError, IndexError):
                    pass
            elif suf == ".els" and len(head) >= 2:
                try:
                    n_ch = int(head[1])
                except ValueError:
                    pass
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="cartool",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            n_states=n_states,
            sfreq=sfreq,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- BESA ---
    if suf in (".avr", ".mul", ".tfc", ".elp", ".bsa") or (
        suf == ".dat" and "<TValues>" in "\n".join(_sniff_text_head(p, 8))
    ):
        head = _sniff_text_head(p, 4)
        companions: list[str] = []
        n_ch = n_t = n_f = None
        sfreq = None
        time_range = None
        if suf == ".avr" and head:
            artifact = "waveforms"
            companions = _find_companions(p, (".elp",))
            m_npts = re.search(r"Npts=\s*(\d+)", head[0])
            m_nch = re.search(r"Nchan=\s*(\d+)", head[0])
            m_tsb = re.search(r"TSB=\s*([+-]?[\d.]+)", head[0])
            m_di = re.search(r"DI=\s*([+-]?[\d.]+)", head[0])
            if m_nch:
                n_ch = int(m_nch.group(1))
            if m_npts:
                n_t = int(m_npts.group(1))
            if m_di and float(m_di.group(1)) > 0:
                di = float(m_di.group(1))
                sfreq = 1000.0 / di
                if m_tsb and n_t:
                    tsb = float(m_tsb.group(1))
                    time_range = (tsb, tsb + (n_t - 1) * di)
        elif suf == ".mul" and head:
            artifact = "waveforms"
            companions = _find_companions(p, (".elp",))
            m_tp = re.search(r"TimePoints=\s*(\d+)", head[0])
            m_ch = re.search(r"Channels=\s*(\d+)", head[0])
            m_si = re.search(r"SamplingInterval\[ms\]=\s*([+-]?[\d.]+)", head[0])
            if m_ch:
                n_ch = int(m_ch.group(1))
            if m_tp:
                n_t = int(m_tp.group(1))
            if m_si and float(m_si.group(1)) > 0:
                sfreq = 1000.0 / float(m_si.group(1))
        elif suf == ".tfc" and head:
            artifact = "tfr"
            companions = _find_companions(p, (".elp",))
            m_nt = re.search(r"NumberTimeSamples=\s*(\d+)", head[0])
            m_nf = re.search(r"NumberFrequencies=\s*(\d+)", head[0])
            m_nc = re.search(r"NumberChannels=\s*(\d+)", head[0])
            if m_nc:
                n_ch = int(m_nc.group(1))
            if m_nt:
                n_t = int(m_nt.group(1))
            if m_nf:
                n_f = int(m_nf.group(1))
        elif suf == ".elp":
            artifact = "montage"
        else:
            artifact = "stats"
            companions = _find_companions(p, (".elp", ".csv"))
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="besa",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            n_freqs=n_f,
            sfreq=sfreq,
            time_range_ms=time_range,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- EEGLAB ---
    if suf in (".set", ".daterp", ".datersp", ".datspec", ".study"):
        companions = _find_companions(p, (".fdt",)) if suf == ".set" else []
        art_map = {
            ".set": "epochs",
            ".daterp": "waveforms",
            ".datersp": "tfr",
            ".datspec": "tfr",
            ".study": "waveforms",
        }
        artifact = art_map[suf]
        n_ch = n_t = None
        sfreq = None
        if suf == ".set":
            try:
                bundle = read_eeglab(p)
                artifact = bundle.artifact_type
                n_ch = bundle.n_channels
                n_t = bundle.n_times
                sfreq = bundle.sfreq
                companions = list(bundle.provenance.companion_files)
            except Exception:
                pass
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="eeglab",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            sfreq=sfreq,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- FieldTrip (.mat) ---
    if suf == ".mat":
        info = sniff_fieldtrip_mat(p)
        artifact = str(info.get("artifact_type", "unknown"))
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="fieldtrip",
            artifact_type=artifact,
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=info,
        )

    return _delegate_legacy_inspect(p)


def _select_fieldtrip_directory_files(mats: list[Path]) -> tuple[Path, Path | None, list[Path]]:
    """Prioritize data structs (timelock/freq/stat/source) over montage structs (elec/grad/layout)."""
    data_mats: list[Path] = []
    elec_mats: list[Path] = []
    other_mats: list[Path] = []
    for cand in mats:
        try:
            ft_type = sniff_fieldtrip_mat(cand).get("ft_type")
        except Exception:
            ft_type = "unknown"
        if ft_type in ("timelock", "freq", "stat", "source"):
            data_mats.append(cand)
        elif ft_type == "elec":
            elec_mats.append(cand)
        else:
            other_mats.append(cand)
    primary = data_mats[0] if data_mats else (other_mats[0] if other_mats else elec_mats[0])
    coords = elec_mats[0] if (elec_mats and elec_mats[0] != primary) else None
    companions = [m for m in mats if m != primary]
    return primary, coords, companions


def _inspect_directory(p: Path) -> InspectionReport:
    # BESA Statistics cluster project
    besa_results = sorted(p.rglob("*Results.dat")) + sorted(p.rglob("*.bsa"))
    if besa_results:
        companions = [str(f) for f in sorted(p.rglob("*.elp")) + sorted(p.rglob("*.csv"))]
        mods, plugins = _recommendations_for("stats")
        return InspectionReport(
            path=str(p),
            software="besa",
            artifact_type="stats",
            companion_files=companions,
            recommended_modules=mods,
            recommended_plugins=plugins,
            details={"primary_results": str(besa_results[0])},
        )

    # Cartool directory
    cartool_data = sorted(p.glob("*.eph")) + sorted(p.glob("*.ep")) + sorted(p.glob("*.seg"))
    if cartool_data:
        primary_report = _inspect_single_file(cartool_data[0])
        coords = sorted(p.glob("*.xyz")) + sorted(p.glob("*.els"))
        primary_report.path = str(p)
        primary_report.companion_files = [str(c) for c in coords]
        primary_report.details["primary_file"] = str(cartool_data[0])
        return primary_report

    # EEGLAB directory
    eeglab_files = (
        sorted(p.glob("*.study")) + sorted(p.glob("*.daterp")) + sorted(p.glob("*.datersp")) + sorted(p.glob("*.set"))
    )
    if eeglab_files:
        primary_report = _inspect_single_file(eeglab_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(eeglab_files[0])
        return primary_report

    # BESA waveform/TFR directory
    besa_files = sorted(p.glob("*.tfc")) + sorted(p.glob("*.avr")) + sorted(p.glob("*.mul"))
    if besa_files:
        primary_report = _inspect_single_file(besa_files[0])
        elps = sorted(p.glob("*.elp"))
        primary_report.path = str(p)
        primary_report.companion_files = [str(e) for e in elps]
        primary_report.details["primary_file"] = str(besa_files[0])
        return primary_report

    # FieldTrip directory
    mats = sorted(p.glob("*.mat"))
    if mats:
        primary, _, companions = _select_fieldtrip_directory_files(mats)
        primary_report = _inspect_single_file(primary)
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(primary)
        if companions:
            primary_report.companion_files = [str(m) for m in companions]
        return primary_report

    return _delegate_legacy_inspect(p)


def inspect_path(path: str | Path) -> InspectionReport:
    """Fingerprint a file or directory to identify software, artifact type, companions, and plotting targets."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    if p.is_file():
        return _inspect_single_file(p)
    return _inspect_directory(p)


def load_analysis(
    path: str | Path,
    *,
    software: str | None = None,
    coords_path: str | Path | None = None,
    header_path: str | Path | None = None,
    fdt_path: str | Path | None = None,
    **kwargs: Any,
) -> AnalysisBundle:
    """Load an external analysis output (Cartool, FieldTrip, EEGLAB, or BESA) into an :class:`AnalysisBundle`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    resolved_sw = software.strip().lower() if software is not None else inspect_path(p).software
    if resolved_sw == "cartool":
        return read_cartool(p, coords_path=coords_path, header_path=header_path, **kwargs)
    if resolved_sw == "fieldtrip":
        if p.is_dir():
            mats = sorted(p.glob("*.mat"))
            if not mats:
                raise IngestionValidationError(f"{p}: no .mat files found for FieldTrip directory load.")
            target, auto_coords, _ = _select_fieldtrip_directory_files(mats)
            if coords_path is None and auto_coords is not None:
                coords_path = auto_coords
            return read_fieldtrip(target, coords_path=coords_path, **kwargs)
        return read_fieldtrip(p, coords_path=coords_path, **kwargs)
    if resolved_sw == "eeglab":
        return read_eeglab(p, fdt_path=fdt_path, **kwargs)
    if resolved_sw == "besa":
        return read_besa(p, coords_path=coords_path, **kwargs)

    raise IngestionValidationError(
        f"{p}: unsupported or unrecognized software {resolved_sw!r}. "
        "Supported universal readers: 'cartool', 'fieldtrip', 'eeglab', 'besa'."
    )


def _apply_ppt_sizing(disp: Any, ppt: bool) -> Any:
    if not ppt:
        return disp
    # Dynamically hook into brainplot.ppt if available on this branch (PR #8 exports
    # compute_ppt_layout + apply_ppt_figure(fig, layout))
    try:
        from . import ppt as ppt_mod  # type: ignore[attr-defined]

        if hasattr(ppt_mod, "apply_ppt_figure"):
            fig = getattr(disp, "fig", None)
            target = fig if fig is not None else disp
            if hasattr(ppt_mod, "compute_ppt_layout"):
                layout = None
                for layout_args in ((), (1, 1), (target,)):
                    try:
                        layout = ppt_mod.compute_ppt_layout(*layout_args)
                        break
                    except TypeError:
                        continue
                if layout is not None:
                    try:
                        res = ppt_mod.apply_ppt_figure(target, layout)
                        return res if isinstance(res, Display) else disp
                    except TypeError:
                        pass
            res = ppt_mod.apply_ppt_figure(target)
            return res if isinstance(res, Display) else disp
        if hasattr(ppt_mod, "apply_ppt_style"):
            return ppt_mod.apply_ppt_style(disp)
    except Exception:
        pass
    fig = getattr(disp, "fig", None)
    if fig is not None:
        fig.set_size_inches(13.333, 7.5, forward=True)
    return disp


def _render_slide14_fallback(bundle: AnalysisBundle, **kwargs: Any) -> Display:
    import matplotlib.pyplot as plt

    payload = bundle.to_slide14_payload()
    gfp = payload.get("gfp")
    labels = payload.get("labels")
    times_ms = payload.get("times_ms")
    if gfp is None:
        raise IngestionValidationError("Slide 14 plugin requires GFP values (from segmentation or waveforms).")
    x = times_ms if times_ms is not None else np.arange(len(gfp), dtype=float)
    fig, ax = plt.subplots(figsize=kwargs.pop("figsize", (7.2, 3.2)), dpi=150, layout="constrained")
    ax.plot(x, gfp, color="#171b21", lw=1.4, label="GFP")
    if labels is not None and len(labels) == len(x):
        from ._slide_helpers import STATE_COLOURS

        for state_id in sorted(int(s) for s in np.unique(labels) if s > 0):
            mask = np.asarray(labels) == state_id
            col = STATE_COLOURS[(state_id - 1) % len(STATE_COLOURS)]
            ax.fill_between(x, 0, gfp, where=mask, color=col, alpha=0.35, step="mid", label=f"S{state_id}")
    ax.set_xlabel("Time (ms)" if times_ms is not None else "Timeframe")
    ax.set_ylabel("GFP (µV)")
    ax.set_title(kwargs.pop("title", f"{bundle.software.upper()} GFP & Segmentation (Slide 14)"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=min(6, max(1, len(ax.get_legend_handles_labels()[0]))), fontsize=8)
    return Display(fig, ax, kind="microstate_approach_gfp")


def _render_slide15_fallback(bundle: AnalysisBundle, **kwargs: Any) -> Display:
    import matplotlib.pyplot as plt

    from ._slide_helpers import STATE_COLOURS

    payload = bundle.to_slide15_payload()
    occ = payload.get("occupancy")
    if not occ:
        raise IngestionValidationError("Slide 15 plugin requires segmentation state labels.")
    names = list(occ.keys())
    shares = [occ[n] * 100.0 for n in names]
    colors = [STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(len(names))]
    fig, ax = plt.subplots(figsize=kwargs.pop("figsize", (5.6, 3.0)), dpi=150, layout="constrained")
    ax.bar(names, shares, color=colors, edgecolor="#171b21", linewidth=0.6)
    ax.set_ylabel("State Share (%)")
    ax.set_title(kwargs.pop("title", f"{bundle.software.upper()} Microstate Share (Slide 15)"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return Display(fig, ax, kind="microstate_approach_share")


def plot_loaded(
    bundle: AnalysisBundle,
    *,
    kind: str | None = None,
    plugin: str | None = None,
    ppt: bool = False,
    **kwargs: Any,
) -> Display:
    """Route a loaded :class:`AnalysisBundle` directly into ``brainplot``'s plotting modules or plugins."""
    import brainplot as bp

    # Optional plugin dispatch (Slide 14 / Slide 15 comparison plugins; PR #8 exports render_plugin)
    if plugin is not None:
        try:
            from . import plugins as plugins_mod  # type: ignore[attr-defined]

            plugin_fn = getattr(plugins_mod, "render_plugin", None) or getattr(plugins_mod, "run_plugin", None)
            if plugin_fn is not None:
                payload = (
                    bundle.to_slide14_payload()
                    if plugin == "microstate_approach_gfp"
                    else bundle.to_slide15_payload()
                    if plugin == "microstate_approach_share"
                    else bundle.to_microstate_payload()
                )
                return _apply_ppt_sizing(plugin_fn(plugin, payload, **kwargs), ppt)
        except Exception:
            pass
        if plugin == "microstate_approach_gfp":
            return _apply_ppt_sizing(_render_slide14_fallback(bundle, **kwargs), ppt)
        if plugin == "microstate_approach_share":
            return _apply_ppt_sizing(_render_slide15_fallback(bundle, **kwargs), ppt)
        raise IngestionValidationError(f"Unknown or unavailable plugin {plugin!r}.")

    art = bundle.artifact_type

    if art == "waveforms":
        payload = bundle.to_erp_payload()
        if payload["times"] is None:
            raise IngestionValidationError(
                "Cannot plot waveforms without a time axis (times_ms is missing). "
                "Pass sfreq= when loading (e.g. load_analysis(path, sfreq=250.0)) or pair a header file such as .eph."
            )
        chosen = kind or "waveform"
        if chosen in ("gfp", "butterfly"):
            disp = bp.microstate.plot(
                payload["data"],
                kind=chosen,
                times=payload["times"],
                unit=payload["unit"],
                **kwargs,
            )
            return _apply_ppt_sizing(disp, ppt)
        if chosen in ("topo", "topomap", "single", "row"):
            info = payload["info"]
            if info is None or bundle.montage is None:
                raise IngestionValidationError("Topomap plotting requires electrode coordinates (montage).")
            evoked = bundle.to_mne_evoked()
            t_kw = kwargs.pop("time", None)
            if t_kw is None and "times" not in kwargs:
                t_kw = float(evoked.times[len(evoked.times) // 2])
            disp = (
                bp.topo.plot(evoked, time=t_kw, **kwargs) if "times" not in kwargs else bp.topo.plot(evoked, **kwargs)
            )
            return _apply_ppt_sizing(disp, ppt)
        disp = bp.erp.plot(
            payload["data"],
            kind=chosen,
            times=payload["times"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "epochs":
        payload = bundle.to_erp_payload()
        chosen = kind or "waveform"
        if chosen == "image":
            # ERP image expects (n_trials, n_times); average across channels if 3-D
            ch_idx = kwargs.pop("channel_index", 0)
            mat = bundle.data[:, ch_idx, :]
            disp = bp.erp.plot(mat, kind="image", times=payload["times"], unit=payload["unit"], **kwargs)
            return _apply_ppt_sizing(disp, ppt)
        disp = bp.erp.plot(
            payload["data"],
            kind=chosen,
            times=payload["times"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "tfr":
        ch = kwargs.pop("channel", None)
        payload = bundle.to_tfr_payload(channel=ch)
        chosen = kind or ("psd" if payload["measure"] == "psd" else "power")
        if chosen == "psd":
            psd_vals = bundle.aux.get("psd_2d")
            y = psd_vals.mean(axis=0) if psd_vals is not None else payload["data_2d"].mean(axis=-1)
            disp = bp.tfr.plot(payload["freqs"], y, kind="psd", **kwargs)
            return _apply_ppt_sizing(disp, ppt)
        disp = bp.tfr.plot(
            payload["data_2d"],
            kind=chosen,
            times=payload["times"],
            freqs=payload["freqs"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "stats":
        payload = bundle.to_stats_payload()
        disp = bp.stats.plot(
            payload["values"],
            kind=kind or "cluster",
            times=payload["times"],
            channels=payload["channels"],
            sig_mask=payload["sig_mask"],
            statistic=payload["statistic"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "source":
        payload = bundle.to_source_payload()
        arr = np.asarray(payload["data"], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
            times = np.array([0.0])
        else:
            times = payload["times"] if payload["times"] is not None else np.arange(arr.shape[1], dtype=float)
        if not np.all(np.isfinite(arr)):
            inside = payload.get("inside")
            if inside is not None:
                inside_arr = np.asarray(inside).ravel()
                if inside_arr.shape[0] == arr.shape[0] and (
                    inside_arr.dtype == bool
                    or (np.issubdtype(inside_arr.dtype, np.number) and np.all(np.isin(inside_arr, (0, 1))))
                ):
                    arr = arr[inside_arr.astype(bool)]
            if arr.shape[0] > 0:
                all_nan_rows = np.all(np.isnan(arr), axis=1)
                if np.any(all_nan_rows):
                    arr = arr[~all_nan_rows]
            if arr.shape[0] == 0:
                raise IngestionValidationError(
                    "Cannot plot source data: no finite inside-brain voxels remain after filtering out NaN rows."
                )
            if not np.all(np.isfinite(arr)):
                raise IngestionValidationError(
                    "Cannot plot source data: non-finite values remain in inside-brain source voxels."
                )
        disp = bp.source.plot(arr, kind=kind or "envelope", times=times, **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "templates":
        import matplotlib.pyplot as plt

        from ._slide_helpers import STATE_COLOURS, common_sphere, shared_vmax, topomap

        payload = bundle.to_microstate_payload()
        centers = payload["centers"]
        state_names = payload["state_names"]
        info = payload["info"]
        n_states = centers.shape[0]
        fig, axes = plt.subplots(1, n_states, figsize=(2.1 * n_states, 2.3), dpi=150, layout="constrained")
        axes_list = [axes] if n_states == 1 else list(axes)
        if bundle.montage is not None and info is not None:
            sphere = common_sphere(info)
            vmax = shared_vmax(centers, info, sphere) or float(np.max(np.abs(centers))) or 1.0
            for idx, (ax, vec, sname) in enumerate(zip(axes_list, centers, state_names)):
                topomap(ax, vec, info, sphere, vmax, STATE_COLOURS[idx % len(STATE_COLOURS)], label=sname)
        else:
            for idx, (ax, vec, sname) in enumerate(zip(axes_list, centers, state_names)):
                ax.bar(np.arange(len(vec)), vec, color=STATE_COLOURS[idx % len(STATE_COLOURS)])
                ax.set_title(sname, fontsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
        return _apply_ppt_sizing(Display(fig, axes_list, kind="microstate_templates"), ppt)

    if art == "segmentation":
        payload = bundle.to_microstate_payload()
        chosen = kind or "ribbon"
        if chosen == "gfp" and payload["gfp"] is not None:
            times = payload["times"] if payload["times"] is not None else np.arange(len(payload["gfp"]), dtype=float)
            disp = bp.microstate.plot(payload["gfp"], kind="gfp", times=times, unit="uV", **kwargs)
            return _apply_ppt_sizing(disp, ppt)
        labels = [f"S{int(v)}" if int(v) > 0 else "U" for v in payload["labels"]]
        disp = bp.microstate.plot(labels, kind=chosen, times=payload["times"], **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "montage":
        import matplotlib.pyplot as plt

        pos = bundle.data
        fig, ax = plt.subplots(figsize=(3.5, 3.5), dpi=150, layout="constrained")
        ax.scatter(pos[:, 0], pos[:, 1], s=28, color="#00468B")
        for i, ch in enumerate(bundle.ch_names):
            ax.text(pos[i, 0], pos[i, 1], f" {ch}", fontsize=7)
        ax.set_aspect("equal")
        ax.set_title(f"{bundle.software.upper()} Electrode Montage ({len(bundle.ch_names)} ch)")
        return _apply_ppt_sizing(Display(fig, ax, kind="montage"), ppt)

    raise IngestionValidationError(f"Unsupported artifact_type {art!r} in plot_loaded().")
