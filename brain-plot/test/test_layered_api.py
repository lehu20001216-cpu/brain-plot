"""Comprehensive tests for the layered domain-namespace API, polymorphic bp.plot(),
kind= validation, backward-compatible DeprecationWarning aliases, real EEGBCI
offline fixture, and documentation/PDF audit.
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.real_eeg_data import FIXTURE_PATH, load_real_eeg_fixture  # noqa: E402


@pytest.fixture(scope="module")
def real_eeg() -> dict:
    return load_real_eeg_fixture()


# ---------------------------------------------------------------------------
# 1. Domain namespace API & kind= consolidation (zero deprecation warnings)
# ---------------------------------------------------------------------------


def test_layered_namespaces_zero_warnings_and_no_subprocess(real_eeg: dict):
    d = real_eeg
    occ_idx = [d["ch_names"].index(c) for c in ("O1", "Oz", "O2") if c in d["ch_names"]]
    psd_ec = d["psd_ec"][:, occ_idx, :].mean(axis=(0, 1))
    psd_eo = d["psd_eo"][:, occ_idx, :].mean(axis=(0, 1))
    scores_mean = d["decoding_scores"].mean(axis=0)
    gen_mean = d["decoding_gen"].mean(axis=0)
    df = pd.DataFrame(
        {
            "cond": ["EC"] * 4 + ["EO"] * 4,
            "alpha": np.concatenate([d["subj_alpha_ec_db"], d["subj_alpha_eo_db"]]),
            "erd": np.concatenate([d["subj_mi_erd_c3"], d["subj_mi_erd_c4"]]),
        }
    )

    with (
        patch.object(bp, "_worker", side_effect=AssertionError("Direct mode must not spawn subprocess")),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", DeprecationWarning)

        # bp.erp
        d1 = bp.erp.plot({"Rest": d["ev_rest"], "Left": d["ev_left"]}, kind="waveform", picks=["Pz", "CPz"])
        assert isinstance(d1, bp.Display) and d1.kind == "erp"
        d1.close()

        d2 = bp.erp.plot(d["single_trials_pz_uv"], kind="image", times=d["erp_times"], unit="uV")
        assert isinstance(d2, bp.Display) and d2.kind == "erp_image"
        d2.close()

        # bp.tfr
        d3 = bp.tfr.plot(d["tfr_right"], kind="power", picks=["C3"], unit="dB")
        assert isinstance(d3, bp.Display) and d3.kind == "tfr"
        d3.close()

        d4 = bp.tfr.plot(d["itc_left"][:, 0].mean(axis=0), kind="itc", times=d["tfr_times"], freqs=d["tfr_freqs"])
        assert isinstance(d4, bp.Display) and d4.kind == "tfr"
        d4.close()

        d5 = bp.tfr.plot(d["psd_freqs"], np.vstack([psd_ec, psd_eo]), kind="psd", labels=["EC", "EO"], bands=True)
        assert isinstance(d5, bp.Display) and d5.kind == "psd"
        d5.close()

        d6 = bp.tfr.plot(d["cluster_tvals"], kind="cluster", times=d["erp_times"], channels=d["cluster_chs"])
        assert isinstance(d6, bp.Display) and d6.kind == "cluster"
        d6.close()

        # bp.topo
        d7 = bp.topo.plot(d["grand_left"], time=0.36, kind="single")
        assert isinstance(d7, bp.Display) and d7.kind == "topomap"
        d7.close()

        d8 = bp.topo.plot(d["grand_left"], times=[0.10, 0.36], kind="row")
        assert isinstance(d8, bp.Display) and len(d8.axes) >= 2
        d8.close()

        d9 = bp.topo.plot(
            d["topo_diff_mean_uv"],
            info=d["info"],
            uncertainty=d["topo_diff_se_uv"],
            kind="uncertainty",
            unit="uV",
        )
        assert isinstance(d9, bp.Display) and d9.kind == "topo_uncertainty" and len(d9.axes) == 2
        d9.close()

        d10 = bp.topo.plot(d["alpha_diff_topo"] * 1e12, info=d["info"], kind="psd", band_label="Alpha")
        assert isinstance(d10, bp.Display) and d10.kind == "psd_topomap"
        d10.close()

        # bp.microstate
        labels = bp.microstate.segment(d["ev_ms_ec"].data, d["ms_templates"], d["sfreq"], min_ms=25.0, sensitive=False)
        d11 = bp.microstate.plot(d["ev_ms_ec"], kind="gfp", labels=labels)
        assert isinstance(d11, bp.Display) and d11.kind == "microstate"
        d11.close()

        d12 = bp.microstate.plot(d["ev_ms_ec"], kind="butterfly", show_gfp=True)
        assert isinstance(d12, bp.Display) and d12.kind == "microstate"
        d12.close()

        d13 = bp.microstate.plot([f"S{int(i) + 1}" for i in labels], kind="occupancy")
        assert isinstance(d13, bp.Display) and d13.kind == "sequence"
        d13.close()

        # bp.decoding
        d14 = bp.decoding.plot(d["decoding_times"], scores_mean, kind="timecourse", chance=0.5)
        assert isinstance(d14, bp.Display) and d14.kind == "mvpa"
        d14.close()

        d15 = bp.decoding.plot(d["decoding_times"], gen_mean, kind="generalization", chance=0.5)
        assert isinstance(d15, bp.Display) and d15.kind == "mvpa"
        d15.close()

        # bp.stats
        d16 = bp.stats.plot(d["cluster_tvals"], kind="cluster", times=d["erp_times"], channels=d["cluster_chs"])
        assert isinstance(d16, bp.Display) and d16.kind == "cluster"
        d16.close()

        d17 = bp.stats.plot(d["conn_matrix"], kind="conn", labels=d["conn_roi_names"])
        assert isinstance(d17, bp.Display) and d17.kind == "conn"
        d17.close()

        d18 = bp.stats.plot(df, x="alpha", y="erd", kind="scatter")
        assert isinstance(d18, bp.Display) and d18.kind == "stats"
        d18.close()

        # bp.source
        d19 = bp.source.plot(d["stc_rois"], kind="timecourse", labels=d["source_roi_names"])
        assert isinstance(d19, bp.Display) and d19.kind == "source"
        d19.close()

        d20 = bp.source.plot(np.zeros((8, 8, 6)), kind="neuro_map", axis=2)
        assert isinstance(d20, bp.Display) and d20.kind == "neuro_map"
        d20.close()

        # bp.behavior
        d21 = bp.behavior.plot(df, x="cond", y="alpha", kind="raincloud")
        assert isinstance(d21, bp.Display) and d21.kind == "behavior"
        d21.close()

        d22 = bp.behavior.plot(df, value="alpha", group="cond", kind="ecdf")
        assert isinstance(d22, bp.Display) and d22.kind == "distribution"
        d22.close()

        d23 = bp.behavior.plot(df, x="alpha", y="erd", hue="cond", kind="grammar", geom="point")
        assert isinstance(d23, bp.Display) and d23.kind == "grammar"
        d23.close()

    bp_deprecations = [
        w for w in caught if issubclass(w.category, DeprecationWarning) and "brainplot" in str(w.message)
    ]
    assert not bp_deprecations, f"New layered API emitted unexpected DeprecationWarnings: {bp_deprecations}"


# ---------------------------------------------------------------------------
# 2. Invalid kind= validation across all 8 domains
# ---------------------------------------------------------------------------


def test_kind_validation_errors(real_eeg: dict):
    d = real_eeg
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.erp.plot(d["grand_left"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.tfr.plot(d["tfr_left"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.topo.plot(d["grand_left"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.microstate.plot(d["ev_ms_ec"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.decoding.plot(d["decoding_times"], d["decoding_scores"].mean(axis=0), kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.stats.plot(d["cluster_tvals"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.source.plot(d["stc_rois"], kind="invalid")
    with pytest.raises(ValueError, match="Unsupported kind"):
        bp.behavior.plot({"a": [1, 2], "b": [3, 4]}, kind="invalid")


# ---------------------------------------------------------------------------
# 3. Top-level polymorphic bp.plot() auto-dispatch
# ---------------------------------------------------------------------------


def test_polymorphic_bp_plot_auto_dispatch(real_eeg: dict):
    d = real_eeg
    epochs = mne.EpochsArray(
        d["single_trials_pz_uv"][:10, None, :] * 1e-6,
        mne.create_info(["Pz"], d["sfreq"], "eeg"),
        tmin=float(d["erp_times"][0]),
        verbose=False,
    )
    spectrum = epochs.compute_psd(fmin=1.0, fmax=40.0, verbose=False)
    df = pd.DataFrame({"g": ["A", "A", "B", "B"], "y": [1.0, 2.0, 3.0, 4.0]})

    with patch.object(bp, "_worker", side_effect=AssertionError("Direct bp.plot() must not spawn subprocess")):
        # Evoked -> ERP waveform
        r1 = bp.plot(d["grand_left"], picks=["Pz"])
        assert isinstance(r1, bp.Display) and r1.kind == "erp"
        r1.close()

        # Evoked + time -> topomap
        r2 = bp.plot(d["grand_left"], time=0.36)
        assert isinstance(r2, bp.Display) and r2.kind == "topomap"
        r2.close()

        # Epochs -> ERP image when sort_by passed
        r3 = bp.plot(epochs, sort_by=np.arange(len(epochs)))
        assert isinstance(r3, bp.Display) and r3.kind == "erp_image"
        r3.close()

        # AverageTFR -> TFR power
        r4 = bp.plot(d["tfr_left"], picks=["C3"], unit="dB")
        assert isinstance(r4, bp.Display) and r4.kind == "tfr"
        r4.close()

        # Spectrum -> PSD
        r5 = bp.plot(spectrum, bands=True)
        assert isinstance(r5, bp.Display) and r5.kind == "psd"
        r5.close()

        # SourceEstimate -> source time-course
        r6 = bp.plot(d["stc_rois"])
        assert isinstance(r6, bp.Display) and r6.kind == "source"
        r6.close()

        # DataFrame -> behavior
        r7 = bp.plot(df, x="g", y="y")
        assert isinstance(r7, bp.Display) and r7.kind == "behavior"
        r7.close()

        # Square connectivity matrix -> conn
        r8 = bp.plot(d["conn_matrix"], labels=d["conn_roi_names"])
        assert isinstance(r8, bp.Display) and r8.kind == "conn"
        r8.close()

        # Temporal generalization (times, square_scores) -> mvpa
        r9 = bp.plot(d["decoding_times"], d["decoding_gen"].mean(axis=0), chance=0.5)
        assert isinstance(r9, bp.Display) and r9.kind == "mvpa"
        r9.close()

        # Sequence of strings -> microstate sequence
        r10 = bp.plot(["S1", "S2", "S1", "S3", "S2"])
        assert isinstance(r10, bp.Display) and r10.kind == "sequence"
        r10.close()


def test_polymorphic_bp_plot_rejects_arbitrary_objects():
    with pytest.raises((TypeError, ValueError)):
        bp.plot(object())
    with pytest.raises((TypeError, ValueError)):
        bp.plot([object(), object()])
    with pytest.raises((TypeError, ValueError)):
        bp.plot(np.array([object()], dtype=object))


# ---------------------------------------------------------------------------
# 4. Backward-compatibility DeprecationWarning tests for ALL legacy flat names
# ---------------------------------------------------------------------------


LEGACY_ATTR_ALIASES = [
    "erp_explore",
    "erp_windows",
    "cluster",
    "erp_image",
    "conn",
    "distribution",
    "grammar",
    "neuro_map",
    "sequence",
    "psd",
    "mvpa",
    "plot_erp_waveform",
    "plot_topomap",
    "plot_topomap_row",
    "plot_butterfly",
    "plot_gfp",
    "plot_tfr",
    "plot_cluster_raster",
    "plot_psd",
    "plot_psd_topomap",
    "plot_mvpa_timecourse",
    "plot_mvpa_generalization",
    "plot_erp_image",
    "plot_behavior",
    "plot_conn",
    "plot_distribution",
    "plot_sequence",
    "plot_stats",
    "plot_grammar",
    "plot_source",
    "plot_neuro_map",
    "STATE_COLOURS",
    "TOPO",
    "common_sphere",
    "topomap",
    "segment",
    "state_colour",
    "to_info_order",
    "shared_vmax",
]


@pytest.mark.parametrize("alias", LEGACY_ATTR_ALIASES)
def test_legacy_flat_alias_emits_deprecation_warning(alias: str):
    with pytest.warns(DeprecationWarning, match=r"brainplot\."):
        obj = getattr(bp, alias)
    assert obj is not None


def test_calling_domain_namespaces_directly_emits_deprecation_warning(real_eeg: dict):
    d = real_eeg
    df = pd.DataFrame({"g": ["A", "A", "B", "B"], "x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 3.0, 4.0, 5.0]})

    with pytest.warns(DeprecationWarning, match=r"brainplot\.erp\.plot"):
        disp = bp.erp(d["grand_left"], picks=["Pz"])
        disp.close()

    with pytest.warns(DeprecationWarning, match=r"brainplot\.tfr\.plot"):
        disp = bp.tfr(d["tfr_left"], picks=["C3"], unit="dB")
        disp.close()

    with pytest.warns(DeprecationWarning, match=r"brainplot\.microstate\.plot"):
        disp = bp.microstate(d["ev_ms_ec"], kind="gfp")
        disp.close()

    with pytest.warns(DeprecationWarning, match=r"brainplot\.stats\.plot"):
        disp = bp.stats(df, x="x", y="y", kind="scatter")
        disp.close()

    with pytest.warns(DeprecationWarning, match=r"brainplot\.source\.plot"):
        disp = bp.source(d["stc_rois"])
        disp.close()

    with pytest.warns(DeprecationWarning, match=r"brainplot\.behavior\.plot"):
        disp = bp.behavior(df, x="g", y="y", kind="box")
        disp.close()


# ---------------------------------------------------------------------------
# 5. Real EEGBCI offline fixture & docs/PDF personal-data audit
# ---------------------------------------------------------------------------


def test_real_eeg_fixture_offline_and_safe(real_eeg: dict):
    assert FIXTURE_PATH.is_file()
    # Explicitly verify allow_pickle=False load succeeds
    with np.load(FIXTURE_PATH, allow_pickle=False) as z:
        assert "ev_left" in z.files and "psd_ec" in z.files
    assert "PhysioNet" in real_eeg["dataset_name"]
    assert real_eeg["dataset_license"] == "ODC-By 1.0"
    assert len(real_eeg["ch_names"]) == 64
    # Berger effect: Eyes Closed occipital alpha > Eyes Open occipital alpha
    assert float(real_eeg["subj_alpha_ec_db"].mean()) > float(real_eeg["subj_alpha_eo_db"].mean())


def test_no_personal_research_conditions_in_readme_docs_or_pdf():
    forbidden = re.compile(r"\bmetaphor\b|\bliteral\b|\brepetition\b|met/lit/rep|隐喻", re.IGNORECASE)
    text_targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        *sorted((REPO_ROOT / "docs" / "manual").glob("*.rst")),
        *sorted((REPO_ROOT / "docs" / "gallery_examples").glob("*.py")),
        REPO_ROOT / "docs" / "gallery_examples" / "README.rst",
    ]
    for path in text_targets:
        content = path.read_text(encoding="utf-8")
        assert not forbidden.search(content), f"Forbidden personal research reference in {path}"

    pdf_path = REPO_ROOT / "docs" / "brain-plot-eeg-guide.pdf"
    assert pdf_path.is_file()
    try:
        from pypdf import PdfReader
    except ImportError:
        return
    reader = PdfReader(str(pdf_path))
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert not forbidden.search(pdf_text), "Forbidden personal research reference found in PDF manual"
    assert "Backward-Compatibility" in pdf_text
    plt.close("all")
