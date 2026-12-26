# -*- coding: utf-8 -*-
"""Tests for kilojoule.fonts, the bundled Latin Modern fonts"""

import logging
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from kilojoule import fonts


def test_four_unmodified_font_files_with_their_license_and_notice():
    names = [p.name for p in fonts.paths()]
    assert names == [
        "lmroman10-bold.otf",
        "lmroman10-bolditalic.otf",
        "lmroman10-italic.otf",
        "lmroman10-regular.otf",
    ]
    for name in ("GUST-FONT-LICENSE.TXT", "README-Latin-Modern.TXT", "NOTICE.md"):
        assert (fonts.FONT_DIR / name).is_file(), name


def test_register_makes_matplotlib_find_the_bundled_files():
    from matplotlib import font_manager

    assert fonts.register() == "Latin Modern Roman"
    for weight, style, stem in [
        ("normal", "normal", "regular"),
        ("normal", "italic", "italic"),
        ("bold", "normal", "bold"),
        ("bold", "italic", "bolditalic"),
    ]:
        prop = font_manager.FontProperties(family=fonts.FAMILY, weight=weight, style=style)
        found = font_manager.findfont(prop, fallback_to_default=False)
        assert found.replace("\\", "/").endswith(f"font_data/lmroman10-{stem}.otf")


def test_register_twice_adds_nothing_more():
    from matplotlib import font_manager

    fonts.register()
    count = len(font_manager.fontManager.ttflist)
    head_log = logging.getLogger("fontTools.ttLib.tables._h_e_a_d")
    filters = len(head_log.filters)
    fonts.register()
    assert len(font_manager.fontManager.ttflist) == count
    assert len(head_log.filters) == filters


def test_the_bundled_files_come_before_the_familys_other_sizes(monkeypatch):
    # as on Linux with LaTeX, whose lmroman5-regular.otf has the same name
    from matplotlib import font_manager

    manager = font_manager.fontManager
    installed = [f for f in manager.ttflist if f.name != fonts.FAMILY]
    other = font_manager.FontEntry(fname="lmroman5-regular.otf", name=fonts.FAMILY, style="normal",
                                   variant="normal", weight=400, stretch="normal", size="scalable")
    monkeypatch.setattr(manager, "ttflist", [other, *installed])
    monkeypatch.setattr(fonts, "_registered", False)
    fonts.register()
    assert [Path(f.fname).name for f in manager.ttflist if f.name == fonts.FAMILY] == [
        *(p.name for p in fonts.paths()), "lmroman5-regular.otf"]


def test_labels_engineers_need_have_glyphs():
    from fontTools.ttLib import TTFont

    cmap = TTFont(fonts.FONT_DIR / "lmroman10-regular.otf").getBestCmap()
    for char in "°·²³−µ":
        assert ord(char) in cmap, char


def test_saving_a_figure_is_quiet(tmp_path):
    """fontTools' 'timestamp seems very low' message is dropped, and the
    text is set in Latin Modern, not a fallback font"""
    pytest.importorskip("matplotlib")
    script = textwrap.dedent(
        f"""
        import warnings
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from kilojoule import fonts
        plt.rcParams["font.family"] = fonts.register()
        plt.rcParams["pdf.fonttype"] = 42
        warnings.simplefilter("error")  # a missing glyph would warn
        fig = plt.figure()
        fig.text(0.5, 0.5, "T = 20 °C, h = 8 W/(m²·K), −10 °C")
        fig.savefig(r"{tmp_path / 'f.pdf'}")
        fig.savefig(r"{tmp_path / 'f.svg'}")
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "timestamp" not in result.stderr
    pdf = (tmp_path / "f.pdf").read_bytes()
    assert b"LMRoman10-Regular" in pdf


def test_import_kilojoule_fonts_does_not_load_matplotlib():
    script = "import sys, kilojoule.fonts; print('matplotlib' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
