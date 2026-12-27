---
title: Figures, parts and snippets
updated: 2026-12-27
---

# Figures, parts and snippets

Drawing a schematic in kiloJoule's figure style, and the ready-made parts and code to start from. [Figures](../figures.md) is the guide.

## The canvas and the style

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.figures.use_style()` | sets the fonts and Matplotlib's defaults for every figure | [Figures](../figures.md) |
| `kj.figures.canvas()` | starts a figure of an exact size, in drawing units | [Size](../figures.md#size) |
| `kj.figures.trim()` | cuts empty margins off a canvas | [Size](../figures.md#size) |
| `kj.figures.save()` | writes the figure as SVG, PDF and PNG | [Figures](../figures.md) |
| `kj.figures.plot_axes()` | a data plot at its final size, in the same style | [Figures](../figures.md) |

```{eval-rst}
.. autofunction:: kilojoule.figures.use_style

.. autofunction:: kilojoule.figures.canvas

.. autofunction:: kilojoule.figures.trim

.. autofunction:: kilojoule.figures.save

.. autofunction:: kilojoule.figures.plot_axes
```

## Labels

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.figures.label()` | a label: a symbol, and its value if you give one | [Labels](../figures.md#labels) |
| `kj.figures.qty()` | a quantity as label text | [Labels](../figures.md#labels) |
| `kj.figures.unit_text()` | units as label text | [Labels](../figures.md#labels) |
| `kj.figures.caption_box()` | a backing for a label that sits over a pattern | [Labels](../figures.md#labels) |

```{eval-rst}
.. autofunction:: kilojoule.figures.label

.. autofunction:: kilojoule.figures.qty

.. autofunction:: kilojoule.figures.unit_text

.. autofunction:: kilojoule.figures.caption_box
```

## Solids and fluids

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.figures.material()`, `kj.figures.material_polygon()` | a cut solid, as a rectangle or any outline | [Parts](../figures.md#parts) |
| `kj.figures.section_lines()`, `kj.figures.stipple()`, `kj.figures.batt()` | the patterns of metal and masonry, board, and insulation | [Parts](../figures.md#parts) |
| `kj.figures.fluid()` | a region of fluid | [Parts](../figures.md#parts) |
| `kj.figures.tube()` | a tube in cross-section, with fluid inside | [Parts](../figures.md#parts) |

```{eval-rst}
.. autofunction:: kilojoule.figures.material

.. autofunction:: kilojoule.figures.material_polygon

.. autofunction:: kilojoule.figures.section_lines

.. autofunction:: kilojoule.figures.stipple

.. autofunction:: kilojoule.figures.batt

.. autofunction:: kilojoule.figures.fluid

.. autofunction:: kilojoule.figures.tube
```

## Arrows and marks

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.figures.heat_arrow()` | heat transfer: a broad filled arrow | [Parts](../figures.md#parts) |
| `kj.figures.flow_arrow()` | fluid motion: a thin arrow with an open head | [Parts](../figures.md#parts) |
| `kj.figures.radiation_arrow()` | radiation: a wavy arrow | [Parts](../figures.md#parts) |
| `kj.figures.dimension()` | a dimension between two points | [Parts](../figures.md#parts) |
| `kj.figures.center_mark()`, `kj.figures.marker()`, `kj.figures.guide()` | a circle's center mark, a numbered callout, a dotted guide line | [Parts](../figures.md#parts) |
| `kj.figures.sun()` | the sun, as a source of radiation | [Parts](../figures.md#parts) |

```{eval-rst}
.. autofunction:: kilojoule.figures.heat_arrow

.. autofunction:: kilojoule.figures.flow_arrow

.. autofunction:: kilojoule.figures.radiation_arrow

.. autofunction:: kilojoule.figures.dimension

.. autofunction:: kilojoule.figures.center_mark

.. autofunction:: kilojoule.figures.marker

.. autofunction:: kilojoule.figures.guide

.. autofunction:: kilojoule.figures.sun
```

## Cycle diagrams and circuits

These draw with [schemdraw](https://schemdraw.readthedocs.io), in the figure style.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.figures.drawing()` | a schemdraw drawing in the figure style | [Cycle diagrams](../figures.md#cycle-diagrams) |
| `kj.figures.schemdraw_style()` | schemdraw's settings in the figure style | [Cycle diagrams](../figures.md#cycle-diagrams) |
| `kj.figures.resistor_chain()` | resistors in a row, for a thermal circuit | [Parts](../figures.md#parts) |

```{eval-rst}
.. autofunction:: kilojoule.figures.drawing

.. autofunction:: kilojoule.figures.schemdraw_style

.. autofunction:: kilojoule.figures.resistor_chain
```

## The gallery of parts

`kj.gallery` has each part of a figure with its picture and the code that draws it. The [VS Code](../editor.md#drawing-a-figure) and JupyterLab extensions show the same list in their Figures view.

| Name | What it does |
| --- | --- |
| `kj.gallery.search()` | the parts that match some words, as a table with their pictures |
| `kj.gallery.get()` | one part, with its code to copy |
| `kj.gallery.ids()` | every part's ID |

```{eval-rst}
.. autofunction:: kilojoule.gallery.search

.. autofunction:: kilojoule.gallery.get

.. autofunction:: kilojoule.gallery.ids

.. autoclass:: kilojoule.gallery.Part
   :members: text, picture, markdown
```

## Snippets

`kj.snippets` has code to start from: plots, property diagrams, tables, solver and optimizer cells. The extensions show the same list in their [Snippets view](../editor.md#starting-from-a-snippet), where a course or a user can add their own.

| Name | What it does |
| --- | --- |
| `kj.snippets.search()` | the snippets that match some words |
| `kj.snippets.get()` | one snippet, with its code to copy |
| `kj.snippets.ids()` | every snippet's ID |

```{eval-rst}
.. autofunction:: kilojoule.snippets.search

.. autofunction:: kilojoule.snippets.get

.. autofunction:: kilojoule.snippets.ids

.. autoclass:: kilojoule.snippets.Snippet
   :members: text, markdown
```
