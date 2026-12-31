---
title: Exporting a notebook
updated: 2026-12-30
---

# Exporting a notebook

A finished notebook becomes a document to hand in, hand out or print: a web page, or a PDF typeset by LaTeX. Both show what the notebook shows, the calculations, tables and plots, with the code left out unless you ask for it.

<!-- kj:skip -->
```python
from kilojoule.export import export_html, export_pdf
```

Each is one call, usually in the notebook's last cell:

<!-- kj:skip -->
```python
export_html()
```

<!-- kj:skip -->
```python
export_pdf()
```

> [!important]
> An export reads the notebook **as saved on disk**. Run it from the top, save it, then export. A cell run after the last save isn't in the export.

## A web page

`export_html()` writes `<notebook name>.html` beside the notebook. It opens in any browser, and the math is drawn there.

| Argument | What it does |
| --- | --- |
| `show_code=True` | include each cell's code (left out by default) |
| `style="report"` | how it looks, if not as the notebook does ([A plainer look](#a-plainer-look)) |
| `embed_images=True` | put the pictures the notebook links to inside the file, so it's one file to send |
| `filename="HW3.ipynb"` | export that notebook, not the one the call is in |
| `handwork="HW3 pages.pdf"` | put the pages of hand work before the parts they belong to ([Hand work](assignments.md#hand-work)) |

## A PDF

`export_pdf()` writes `<notebook name>.pdf` beside the notebook. The equations are typeset by LaTeX, a states table is a real table, and an equation too long for the page goes on over several lines: it's broken at its `=` signs, then between its terms and factors. A fraction too wide for the page has its numerator or denominator broken the same way, and so has what's in a wide pair of brackets: a sum, or a function's arguments. A calculation stays on one page, but a long one, such as a derivation of more than 15 lines, can go on over the next.

It needs pandoc and a LaTeX installation, and [installing LaTeX](install.md#latex) has the steps for each system:

- **On Windows,** [MiKTeX](https://miktex.org) for most people. It installs quickly, then downloads LaTeX's packages as your documents need them, so the first PDF takes longer and needs the internet. [TeX Live](https://tug.org/texlive/) has every package from the start, in about 10 GB, and suits a shared computer or one that's often offline. [MiKTeX or TeX Live](install.md#miktex-or-tex-live-on-windows) compares them.
- **On a Mac,** [MacTeX](https://tug.org/mactex/), which is TeX Live for the Mac.
- **On Linux,** TeX Live, from your package manager.

They all give the same PDF. kiloJoule uses the first of `xelatex`, `lualatex` and `pdflatex` that it finds.

| Argument | What it does |
| --- | --- |
| `output="Submissions/HW3.pdf"` | where to write the PDF: a file, or a folder |
| `show_code=True` | include each cell's code |
| `style="report"` | how it looks, if not as the notebook does ([A plainer look](#a-plainer-look)) |
| `title="Example 3.2: Turbine"` | the document's title |
| `margin="1in"` | the page margin (0.75 in by default) |
| `header_left=`, `header_center=`, `header_right=` | text at the top of every page |
| `footer_left=`, `footer_center=`, `footer_right=` | text at the bottom; the page number is in the center by default |
| `engine="lualatex"` | the LaTeX program to use |
| `filename="HW3.ipynb"` | export that notebook, not the one the call is in |
| `handwork="HW3 pages.pdf"` | put the pages of hand work before the parts they belong to |
| `keep_intermediate=True` | keep the `.tex` and `.log` files, to see why an export failed |

In a header or footer, `{page}` is the page number and `{pages}` the number of pages:

<!-- kj:skip -->
```python
export_pdf(header_left="ME 321", header_right="Homework 3", footer_center="Page {page} of {pages}")
```

- **A failed export leaves the last PDF in place.** The error gives LaTeX's own message and where its log is.
- **Math you write yourself** in a Markdown cell or a string has to work in LaTeX as well as in the notebook. `\boxed`, `\frac`, `\text` and `\underset` do. Commands that only one of them has don't.
- **Footnotes** are at the bottom of their page, with symbols that start again on each page ([Footnotes](equations.md#footnotes)). On a web page they're at the end of their cell, as in the notebook. That uses LaTeX's `footmisc` package; without it the marks go on from page to page.
- **Pictures the notebook refers to** by a relative path are found, because the PDF is built in the notebook's folder.

## A plainer look

An export looks as the notebook does: uncertain digits in gray, an unknown's orange dot, a box around a result. That helps someone follow the work. A report or a paper usually wants plain black type, and `style=` gives it, without running the notebook again:

<!-- kj:skip -->
```python
export_pdf(style="report")
export_html(style="publication")
```

| `style=` | What the export looks like |
| --- | --- |
| `"current"` | as the notebook does (the default) |
| `"report"` | all in black, with each ± at the size of its value; boxes and double underlines stay |
| `"publication"` | a report with no boxes, double underlines or shading around results |

A value shown in the notebook as $3{\color{gray}{75}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 24}}}\ \mathrm{W}$ is $375 \pm 24\ \mathrm{W}$ in a report.

The two styles are made of three changes, and any of them can be asked for by itself or with others, as in `style="black,unboxed"`:

| Change | What it does |
| --- | --- |
| `"black"` | takes the colors out of equations, tables and text, yours in Markdown cells too, and prints links and code in black or gray |
| `"full-size"` | writes the ± of an uncertainty at the size of its value |
| `"unboxed"` | takes the boxes, double underlines and shading off results |

To have every export of a notebook or a course in one style, make it a setting. `style=` in an export goes before it:

<!-- kj:skip -->
```python
kj.setup("thermo", display={"export_style": "report"})
```

From a terminal, `kilojoule homework export` and `kilojoule assignments build` take `--export-style report`. Without it they use the style the notebook sets.

- **The notebook itself doesn't change.** It keeps its colors, and can be exported in another style next.
- **The same digits and steps are shown.** To leave out steps, or the ± itself, change what the notebook shows ([What's shown](calculations.md)) and run it again.
- **Pictures and plots keep their colors.** They're finished pictures by the time they're exported, so choose a plot's colors where you make it.
- **An unknown's mark stays**, in black, because it says something the symbol alone doesn't.
- **Boxes you write yourself** in a Markdown cell stay.

## Many notebooks at once

`export_html()` and `export_pdf()` export a notebook as it was saved, without running it. To run notebooks from the top and export each, from a terminal or a build:

- **A course's problems:** `kilojoule assignments build` runs each solution and writes its student version, worksheet, PDF and web page ([Student versions](assignments.md)).
- **A student's homework:** `kilojoule homework export` checks the notebook and makes the files to turn in ([Checking and turning in homework](homework.md)).
- **Any folder of notebooks:** `tools/pdf_export/export_notebook_to_pdf.py`, in kiloJoule's repository, runs a notebook and writes its PDF with nothing but the standard library, for a build server. It has no styles: the PDF looks as the notebook does.

## In a browser

The [site that runs in your browser](lite.md) can't export: these calls need nbconvert, pandoc and LaTeX, which a browser's Python doesn't have. Use the browser's own Print, to paper or to a PDF, or install kiloJoule.

## From here

- [Student versions](assignments.md): exports of a problem for a class.
- [Grading rubrics](rubrics.md): `export_rubric()`, the rubric from the same notebook.
- [Checking and turning in homework](homework.md).
