---
title: Calculations and display
updated: 2026-12-27
---

# Calculations and display

What shows a notebook's work: the `%%kilojoule` cell, and the calls that show an equation, text or a list of values from any cell.

## The cell magic

The magic isn't a function, so its flags and markers are in the guide: [Calculations with `%%kilojoule`](../calculations.md).

| Written | What it does |
| --- | --- |
| `%%kilojoule` | first line of a cell: shows each calculation in the cell |
| `%%kj` | the same, in short |
| `%kilojoule x = ...`, `%kj x = ...` | shows one line, in a cell that is otherwise plain Python |
| `%%showcalc` | the magic's name before 0.7.0: it still works, with a warning, until 1.0 |

`kj.Calculations` is the class the magic runs. A notebook has no need to call it.

## Equations, text and values

These work in any cell, with or without the magic.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Equation` | shows an equation, without running it unless you ask | [Shown equations](../equations.md#shown-equations) |
| `kj.Text` | shows text with values in it, from a template string | [Text with live values](../equations.md#text-with-live-values) |
| `kj.Summary` | lists the notebook's values, or the ones you name, and its tables | [Your first notebook](../first-notebook.md) |
| `kj.cancel()` | marks a term that cancels, and strikes it out where it's shown | [Shown equations](../equations.md#shown-equations) |

```{eval-rst}
.. autoclass:: kilojoule.Equation
   :members: display, markdown

.. autoclass:: kilojoule.Text
   :members: display

.. autoclass:: kilojoule.Summary

.. autofunction:: kilojoule.cancel
```

## From here

- [Setup and settings](notebook.md): `kj.set_latex` and `kj.Style`, which change how names and roles are shown.
- [Exporting, homework and teaching](teaching.md): `export_html()` and `export_pdf()`.
