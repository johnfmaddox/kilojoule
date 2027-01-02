"""The docs' own styles (docs/_static/kilojoule.css)"""

import re
from pathlib import Path

CSS = Path(__file__).parents[1] / "docs" / "_static" / "kilojoule.css"

#: the theme's colors for what a panel can hold, each dark, or pale, in its dark scheme
THEMED = ("--color-inline-code-background", "--color-table-header-background", "--color-table-border",
          "--color-link", "--color-link--hover", "--color-link--visited", "--color-link--visited--hover")


def _rules():
    """Each rule's selectors and its declarations"""
    text = re.sub(r"/\*.*?\*/", "", CSS.read_text(encoding="utf-8"), flags=re.S)
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text):
        declared = dict(line.split(":", 1) for line in body.split(";") if ":" in line)
        yield ([s.strip() for s in selectors.split(",")], {k.strip(): v.strip() for k, v in declared.items()})


def test_a_white_panel_has_light_colors_for_what_is_in_it():
    """A panel that's white in the dark theme too has to set the theme's colors for its table headings, code
    and links, or they're dark boxes on it"""
    rules = list(_rules())
    own = dict(next(d for s, d in rules if s == [":root"]))
    panels = [s for selectors, d in rules if d.get("background") == "#fff" and "color" in d for s in selectors]
    assert {".docutils.container.kj-output", ".admonition.example"} <= set(panels)
    for panel in panels:
        colors = {k: v for selectors, d in rules if panel in selectors for k, v in d.items()}
        assert [name for name in THEMED if name not in colors] == [], panel
        for name in THEMED:  # a color of this file's, the same in both schemes, not one of the theme's
            assert re.fullmatch(r"var\((--kj-[a-z]+)\)", colors[name]).group(1) in own, (panel, name)
