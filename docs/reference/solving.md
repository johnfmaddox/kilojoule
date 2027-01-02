---
title: Solving and optimizing
updated: 2026-12-27
---

# Solving and optimizing

Declaring what's unknown, solving equations, and picking the best design. The guides are [Solving equations](../solver.md) and [Optimizing a design](../optimizer.md).

In a `%%kilojoule` cell, an equation is a line with `==`, and the cell's `--solve` flag or the `solver.enabled` setting has it solved. The calls here are what those lines are written with, and what does the same in plain Python.

## Unknowns

| Name | What it does | Guide |
| --- | --- | --- |
| `Unknown()` | declares an unknown, with the units to report it in | [Solving equations](../solver.md#equations) |
| `Variable()` | declares an independent variable, such as time or position | [Differential equations](../solver.md#differential-equations) |

```{eval-rst}
.. autofunction:: kilojoule.Unknown

.. autofunction:: kilojoule.Variable
```

## Derivatives and integrals

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.d()`, or `d()` | a differential: `d(T)/d(t)` is a derivative | [Differential equations](../solver.md#differential-equations) |
| `kj.at()` | a function or a derivative at one point, for a boundary condition | [Differential equations](../solver.md#differential-equations) |
| `kj.Integral()` | the integral of a function over a variable | [Integrals](../solver.md#integrals) |

```{eval-rst}
.. autofunction:: kilojoule.d

.. autofunction:: kilojoule.at

.. autofunction:: kilojoule.Integral
```

## Solving in plain Python

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.solve()` | solves equations for their unknowns, outside a `%%kilojoule` cell | [In plain Python](../solver.md#in-plain-python) |
| `kj.Solution` | what `kj.solve()` and the optimizer's calls give back: the values, by name | [In plain Python](../solver.md#in-plain-python) |

```{eval-rst}
.. autofunction:: kilojoule.solve

.. autoclass:: kilojoule.Solution
```

## Optimizing

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Design()` | declares a design variable, with its range or its choices | [Design variables](../optimizer.md#design-variables) |
| `kj.minimize()`, `kj.maximize()` | pick the design that makes a result smallest, or largest | [The objective](../optimizer.md#the-objective) |
| `kj.target()` | picks the design that brings a result closest to a value | [Aiming at a target](../optimizer.md#aiming-at-a-target) |
| `kj.tradeoff()` | finds the designs that trade one goal off against another | [Trading off objectives](../optimizer.md#trading-off-objectives) |
| `kj.Front` | what `kj.tradeoff()` gives: a row for each design on the front | [Trading off objectives](../optimizer.md#trading-off-objectives) |

```{eval-rst}
.. autofunction:: kilojoule.Design

.. autofunction:: kilojoule.minimize

.. autofunction:: kilojoule.maximize

.. autofunction:: kilojoule.target

.. autofunction:: kilojoule.tradeoff

.. autoclass:: kilojoule.Front
   :members: to_pandas
```
