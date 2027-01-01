---
title: Figures
status: draft
updated: 2026-12-31
---

# Figures

`kj.figures` draws course schematics and plots in one style. Colors, line weights, type sizes and material patterns are named tokens, and the parts (cut solids, fluids, arrows, dimensions, labels, networks, plot axes) are drawn with those tokens, so a figure never needs a color or a width of its own.

![The style's arrows, materials, fluids, labels and plot colors](_static/figures/style-card.svg)

```python
import kilojoule as kj
from kilojoule import Quantity

fs = kj.figures
fs.use_style()

fig, ax = fs.canvas(8, 4.6)
fs.fluid(ax, 0, 1.2, 3, 2.4)
fs.material(ax, 3, 1.2, 1.5, 2.4, "metal")
fs.heat_arrow(ax, (1.8, 2), (5.8, 2))
fs.label(ax, (6.3, 2), "q''", role="unknown", ha="left")
fs.label(ax, (0.2, 3.1), r"T_\infty", Quantity(80, "degC"), ha="left")
fs.dimension(ax, (3, 1.2), (4.5, 1.2), -0.5, "L", Quantity(12, "mm"))
fs.save(fig, "plate", "attachments")
```

![Heat passing from a fluid through a metal plate](_static/figures/plate.svg)

`use_style()` sets matplotlib's defaults for the session, so call it once, before drawing. Other plots drawn afterward in the same notebook use the style too. Importing `kj.figures` changes nothing in matplotlib by itself, and drawing without the style gives a warning.

## Size

A schematic is drawn in drawing units: 1 u is half an inch at the figure's printed size, which is schemdraw's own scale. `canvas(13, 8)` is 6.5 in wide, a full page's text width. `trim(fig, ax, left=1)` cuts an empty margin and keeps the scale.

`plot_axes("full", 3.4)` gives a plot's axes: the width is `"full"` (6.5 in), `"two-thirds"`, `"half"` or a number of inches, and the height is in inches.

`save(fig, name, folder)` writes an SVG (for notebooks), a PDF (for LaTeX) and a PNG, all with a transparent background. If the edge of a `plot_axes()` figure would cut a label off, it makes the plot smaller to fit it.

## Labels

| Call | Shows |
| --- | --- |
| `label(ax, xy, "T_s")` | the symbol; write LaTeX math without the `$` |
| `label(ax, xy, "T_s", Quantity(20, "degC"))` | the symbol and its value, with units |
| `label(ax, xy, "T_s", role="unknown")` | a quantity to find: the symbol and "= ?" |
| `label(ax, xy, text="indoor air", size="small")` | a caption in gray |

A word in a subscript is set upright, as in a calculation: `label(ax, xy, "T_{sat}")` shows $T_{\mathrm{sat}}$. A subscript after primes sits under them: `q''_s` shows $q_s''$. `save()` does the same for the math in any other text of the figure, and capitalizes the axis labels of a plot: `pressure (kPa)` becomes "Pressure (kPa)".

Give values as quantities, not text, so the units are always set the same way. `qty(q, 1)` rounds to one decimal place, and writes a number that would round to zero with a power of ten. Other keywords (`ha`, `va`, `color`, `bbox`, `gid`) go to matplotlib's `ax.text`; `bbox=caption_box()` puts a see-through gray box with a hairline border behind a label over a pattern.

## Parts

| Part | Draws |
| --- | --- |
| `material(ax, x, y, w, h, kind)`, `material_polygon(ax, points, kind)` | a cut solid: `metal`, `masonry`, `board`, `wood`, `insulation` or `glass` |
| `tube(ax, center, D)` | a tube in cross-section |
| `fluid(ax, x, y, w, h)` | a fluid region, in gray; add `"water"` for water (blue) or `"air"` for air (empty). When a figure has the same fluid at two temperatures, use `"hot"` and `"cold"` instead |
| `section_lines(ax, patch, "metal")` | the section lines of `metal` or `masonry` over any matplotlib patch, such as a ring |
| `heat_arrow`, `flow_arrow`, `radiation_arrow` `(ax, start, end)` | heat transfer (broad), fluid motion (thin, with a swept-back head), radiation (wavy). `flow_arrow` curves with `bend=0.3` |
| `axis_arrow(ax, start, end)` | the direction of a coordinate, such as x along a fin: thin and black, so that it isn't read as a flow |
| `velocity_arrow`, `acceleration_arrow` `(ax, start, end)` | a velocity (one filled head) and an acceleration (two heads, one behind the other), each in its own color. Both curve with `bend=0.3` |
| `rotation_arrow(ax, center, radius, start, end)` | an angular velocity, along an arc from one angle to another in degrees: counterclockwise when `end` is the greater, clockwise when it's the less. `kind="acceleration"` gives an angular acceleration its two heads |
| `dimension(ax, p1, p2, offset, "L", value)` | a dimension line, `offset` to the left of the direction from `p1` to `p2`. Its arrows go outside when there's no room for them between the points; `arrows="inside"` or `"outside"` decides it yourself. A label too wide for its place beside the line is moved out to clear it |
| `center_mark(ax, center, r)`, `guide(ax, p1, p2)` | a circle's center, a dotted alignment line |
| `marker(ax, xy, 1)` | a number in a circle, for a location the problem asks about |
| `sun(ax, center)` | the sun, as a source of radiation |
| `resistor_chain(ax, xs, y)` | thermal resistances in series, with a node at each `x` |

For anything else, draw with matplotlib and the tokens, with `arrowstyle=Stealth()` for the head of a flow arrow and `Heads(2)` for an acceleration's: `INK` (outlines), `INK2` (dimensions, captions), `RULE` (guides), `ROLE["heat"]`, `FLUID["cold"]`, `SERIES[0]` (plotted lines, in order), `LW["outline"]` and `FONT["small"]`.

Metal and masonry have the ANSI section lines for steel (pairs) and brick (single). Draw one large arrow for a heat transfer, outside the solid where there's room, not several small ones. A row of arrows shows a uniform flux.

Each arrow and material differs from the others by its shape or pattern as well as its color, so a figure still reads when it's printed in grayscale.

To see each part drawn, with its code to insert or copy, open the [VS Code extension's Figures view](editor.md#drawing-a-figure), or run `kj.gallery.search()` and `kj.gallery.get("tube")` in a notebook.

## Cycle diagrams

Importing kiloJoule's cycle components makes the style [schemdraw](https://schemdraw.readthedocs.io)'s default, so a plain `schemdraw.Drawing()` made after that has it, circuits included, with 12 pt labels. Settings you made before the import are kept. For schemdraw's own look (2 pt black lines, 14 pt sans-serif), call `schemdraw.config()` after the import.

To save a diagram with `save()` or draw it beside the parts above, make it with `drawing()`:

```python
from kilojoule.schemdraw import thermo

with kj.figures.drawing(show=False) as d:
    turbine = d.add(thermo.Turbine().label("turbine"))
    d.add(thermo.Pipe().at(turbine.botlarge).shape("S E").state_label("2"))
kj.figures.save(d, "turbine", "attachments")
```

![A turbine with a pipe and a numbered state](_static/figures/turbine.svg)

In a notebook, leave out `show=False` to see the drawing under the cell. `drawing(ax)` draws on a canvas, with 10 pt labels to match the canvas's own.

## Text set by LaTeX

`use_style("latex")` has LuaLaTeX set the text, for figures that go into a LaTeX document. It needs a TeX installation and `pdftocairo` (part of poppler), and takes about 5 s for each figure. Include the PDF in the document. To have the labels in the document's own fonts instead, `save(fig, name, folder, pgf=True)` writes a `.pgf` file too, to `\input`. The same labels work with both.
