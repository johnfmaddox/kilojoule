---
title: Exporting a notebook
updated: 2026-12-27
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
| `embed_images=True` | put the pictures the notebook links to inside the file, so it's one file to send |
| `filename="HW3.ipynb"` | export that notebook, not the one the call is in |
| `handwork="HW3 pages.pdf"` | put the pages of hand work before the parts they belong to ([Hand work](assignments.md#hand-work)) |

## A PDF

`export_pdf()` writes `<notebook name>.pdf` beside the notebook. The equations are typeset by LaTeX, a states table is a real table, and an equation too long for the page is broken at its `=` signs.

It needs a LaTeX installation: [TeX Live](https://tug.org/texlive/) or [MiKTeX](https://miktex.org), which give `xelatex`, `lualatex` or `pdflatex`. kiloJoule uses the first of those it finds.

| Argument | What it does |
| --- | --- |
| `output="Submissions/HW3.pdf"` | where to write the PDF: a file, or a folder |
| `show_code=True` | include each cell's code |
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
- **Footnotes** are at the bottom of their page, with symbols that start again on each page ([Footnotes](equations.md#footnotes)). That uses LaTeX's `footmisc` package; without it the marks go on from page to page.
- **Pictures the notebook refers to** by a relative path are found, because the PDF is built in the notebook's folder.

## Many notebooks at once

`export_html()` and `export_pdf()` export a notebook as it was saved, without running it. To run notebooks from the top and export each, from a terminal or a build:

- **A course's problems:** `kilojoule assignments build` runs each solution and writes its student version, worksheet, PDF and web page ([Student versions](assignments.md)).
- **A student's homework:** `kilojoule homework export` checks the notebook and makes the files to turn in ([Checking and turning in homework](homework.md)).
- **Any folder of notebooks:** `tools/pdf_export/export_notebook_to_pdf.py`, in kiloJoule's repository, runs a notebook and writes its PDF with nothing but the standard library, for a build server.

## In a browser

The [site that runs in your browser](lite.md) can't export: these calls need nbconvert, pandoc and LaTeX, which a browser's Python doesn't have. Use the browser's own Print, to paper or to a PDF, or install kiloJoule.

## From here

- [Student versions](assignments.md): exports of a problem for a class.
- [Grading rubrics](rubrics.md): `export_rubric()`, the rubric from the same notebook.
- [Checking and turning in homework](homework.md).
