---
title: Formulas and sources
updated: 2026-12-27
---

# Formulas and sources

The formula library, a formula itself, and the list of sources a notebook used. The guides are [Formulas](../formulas.md) and [Sources](../sources.md). Each formula has its own entry in [Formula sets](../formulas/index.md).

## Finding and calling formulas

A formula is called by its name: `kj.formulas.dittus_boelter(Re_D=..., Pr=...)`. The calls here find one.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.formulas.search()` | the formulas that match some words | [Finding a formula](../formulas.md#finding-a-formula) |
| `kj.formulas.browse()` | a search with buttons and lists, in a notebook | [Browsing with widgets](../formulas.md#browsing-with-widgets) |
| `kj.formulas.get()` | a formula by its name or ID | [Using a formula](../formulas.md#using-a-formula) |
| `kj.formulas.sets()` | the formula sets, by name | [Adding formulas](../formulas.md#adding-formulas) |
| `kj.formulas.ids()` | every formula's ID | |

```{eval-rst}
.. autofunction:: kilojoule.formulas.search

.. autofunction:: kilojoule.formulas.browse

.. autofunction:: kilojoule.formulas.get

.. autofunction:: kilojoule.formulas.sets

.. autofunction:: kilojoule.formulas.ids

.. autoclass:: kilojoule.formulas.FormulaList
   :members: search, where, ids, ranges, markdown

.. autoclass:: kilojoule.formulas.FormulaSet
   :members: search, where, docs_url
```

## A formula

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Formula` | a ready-made equation with its source, range and cases | [Using a formula](../formulas.md#using-a-formula) |
| `.info()`, `.show()` | everything about it, or its equation as it's shown | [Showing a formula](../formulas.md#showing-a-formula) |
| `.solved_for()` | the formula rearranged for another of its symbols | [In a `%%kilojoule` cell](../formulas.md#in-a-kilojoule-cell) |
| `.check()` | whether some values are inside its range | [Using a formula](../formulas.md#using-a-formula) |
| `.code()` | code that computes it without kiloJoule | [Copying a formula out](../formulas.md#copying-a-formula-out) |

```{eval-rst}
.. autoclass:: kilojoule.Formula
   :members: info, show, markdown, evaluate, function, solved_for, check, balance, case, plot, related, code, template, source, citations, references, docs_url

.. autoexception:: kilojoule.formulas.FormulaRangeWarning

.. autoexception:: kilojoule.formulas.FormulaRangeError
```

## Formulas of your own

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.formulas.add()` | adds a formula defined in the notebook | [In a notebook](../formulas.md#in-a-notebook) |
| `kj.formulas.reload()` | reads the formula files again, after one is added or changed | [Adding formulas](../formulas.md#adding-formulas) |
| `kj.formulas.validate()` | what's wrong with formula files | [Checking a set](../formulas.md#checking-a-set) |
| `kj.formulas.problems()` | the formula files that couldn't be read | [Checking a set](../formulas.md#checking-a-set) |

```{eval-rst}
.. autofunction:: kilojoule.formulas.add

.. autofunction:: kilojoule.formulas.reload

.. autofunction:: kilojoule.formulas.validate

.. autofunction:: kilojoule.formulas.problems

.. autoexception:: kilojoule.formulas.FormulaError

.. autoexception:: kilojoule.formulas.FormulaFileWarning
```

## Sources

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Sources()` | lists the sources of every property and formula the notebook used | [Sources](../sources.md) |
| `kilojoule.references.Reference` | one source: a paper, a book, a database | [Other forms](../sources.md#other-forms) |
| `kilojoule.references.get()`, `cite()` | a source by its key, and a citation for it | |

```{eval-rst}
.. autoclass:: kilojoule.Sources
   :members: references, bibtex, markdown

.. autoclass:: kilojoule.references.Reference
   :members: short, link, bibtex

.. autoclass:: kilojoule.references.Correlation
   :members: citation

.. autofunction:: kilojoule.references.get

.. autofunction:: kilojoule.references.cite

.. autofunction:: kilojoule.references.all_references
```
