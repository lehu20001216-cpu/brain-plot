"""Regression and rendering tests for opt-in presentation styles."""

from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_style import (
    IdentityRegistry,
    PALETTES,
    contrast_ratio,
    get_preset,
    panel_label,
    quiet_grid,
    rc_params,
    readable_ink,
)


def check_profile_render(tmp_path, preset, width):
    p = get_preset(preset)
    registry = IdentityRegistry.for_preset(preset)
    with plt.rc_context(rc_params(preset)):
        fig, ax = plt.subplots(figsize=(width / 25.4, 80 / 25.4))
        for index in range(7):
            ax.plot(
                [0, 1, 2, 3],
                [index, index + 0.4, index - 0.3, index + 0.2],
                label=f"Response {index + 1}",
                **registry.series_encoding(str(index)),
            )
        quiet_grid(ax)
        ax.set_title("Response time and group contrasts")
        ax.set_xlabel("Time (ms)")
        ax.legend(ncols=2)
        assert not ax.spines["right"].get_visible()
        assert ax.get_axisbelow() is True
        assert any(line.get_visible() for line in ax.get_ygridlines())
        assert not any(line.get_visible() for line in ax.get_xgridlines())
        assert tuple(round(value * 25.4) for value in fig.get_size_inches()) == (width, 80)
        out_svg, out_png = tmp_path / "plot.svg", tmp_path / "plot.png"
        fig.savefig(out_svg, metadata={"Date": None})
        fig.savefig(out_png, dpi=p["dpi"])
        assert out_png.stat().st_size >= 10_000
        root = ET.parse(out_svg).getroot()
        assert root.attrib["width"].endswith("pt")
        assert any(
            node.text == "Response time and group contrasts" for node in root.iter("{http://www.w3.org/2000/svg}text")
        )
        out_again = tmp_path / "repeat.svg"
        fig.savefig(out_again, metadata={"Date": None})
        assert out_svg.read_bytes() == out_again.read_bytes()
        plt.close(fig)


def test_paper_identity_and_typography_preserved():
    reg = IdentityRegistry.for_preset("brain-paper")
    assert [reg.color_for_series(name) for name in "AB"] == [
        (PALETTES["okabe_ito_print"][0], "-"),
        (PALETTES["okabe_ito_print"][1], "-"),
    ]
    assert "marker" not in reg.series_encoding("A")
    assert "axes.titlelocation" not in rc_params("brain-paper")
    assert get_preset("brain-paper")["font_size"] == 7.0


def test_accessible_colors_and_stable_secondary_encodings():
    reg = IdentityRegistry.for_preset("brain-accessible")
    styles = [reg.series_encoding(str(i)) for i in range(7)]
    assert len({s["linestyle"] for s in styles}) == 7
    assert len({s["marker"] for s in styles}) == 7
    assert all(contrast_ratio(s["color"], "white") >= 3 for s in styles)
    assert reg.series_encoding("2", "#124444") == styles[2]
    override = IdentityRegistry.for_preset("brain-accessible", palette_name="lancet")
    assert override.color_for_series("A", "#123456", "--") == ("#123456", "--")
    assert override.color_for_series("B")[0] == PALETTES["lancet"][1]


def test_label_contrast_and_long_panel_names():
    for background in ("black", "white", "#777777", "#32646f", "#da4758"):
        assert contrast_ratio(readable_ink(background), background) >= 4.5
    assert [panel_label(i) for i in (0, 25, 26, 51, 52, 701, 702)] == ["a", "z", "aa", "az", "ba", "zz", "aaa"]
    assert [panel_label(i, "legacy") for i in (0, 25)] == ["A", "Z"]
    assert panel_label(26, "nature") == "aa"
    for index in (-1, 1.5, True):
        try:
            panel_label(index)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid index did not fail: {index!r}")


class TestStyleUpgrade(unittest.TestCase):
    def test_editorial(self):
        with tempfile.TemporaryDirectory() as output:
            check_profile_render(Path(output), "brain-editorial", 180)

    def test_accessible(self):
        with tempfile.TemporaryDirectory() as output:
            check_profile_render(Path(output), "brain-accessible", 180)

    def test_talk(self):
        with tempfile.TemporaryDirectory() as output:
            check_profile_render(Path(output), "brain-talk", 192)

    def test_legacy_defaults(self):
        test_paper_identity_and_typography_preserved()

    def test_encodings(self):
        test_accessible_colors_and_stable_secondary_encodings()

    def test_annotation(self):
        test_label_contrast_and_long_panel_names()


if __name__ == "__main__":
    unittest.main()
