---
title: Matrices, index notation and vector calculus
updated: 2026-12-27
---

# Matrices, index notation and vector calculus

Matrices and vectors with units, sums written with indices, and the operators of vector calculus. [Matrices and vectors](../matrices.md) is the guide.

## Matrices and vectors

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.matrix()` | a matrix, from its rows | [Making them](../matrices.md#making-them) |
| `kj.vector()` | a vector, from its elements | [Making them](../matrices.md#making-them) |
| `kj.dot()`, `kj.cross()` | the dot and cross products of two vectors | [In notation](../matrices.md#in-notation) |
| `kj.det()`, `kj.inv()` | the determinant and the inverse of a matrix | [In notation](../matrices.md#in-notation) |
| `kj.norm()` | the length of a vector | [In notation](../matrices.md#in-notation) |

```{eval-rst}
.. autofunction:: kilojoule.matrix

.. autofunction:: kilojoule.vector

.. autofunction:: kilojoule.dot

.. autofunction:: kilojoule.cross

.. autofunction:: kilojoule.det

.. autofunction:: kilojoule.inv

.. autofunction:: kilojoule.norm
```

## Index notation

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Index` | an index, or several: `i, j = kj.Index("i j")` | [Index notation](../matrices.md#index-notation) |
| `kj.tensor()` | an array of any number of dimensions, to write with indices | [Index notation](../matrices.md#index-notation) |
| `kj.kronecker` | the Kronecker delta: `kj.kronecker[i, j]` is 1 where its indices are equal, else 0 | [Index notation](../matrices.md#index-notation) |
| `kj.levi_civita` | the permutation symbol: `kj.levi_civita[i, j, k]` is 1, −1 or 0 | [Index notation](../matrices.md#index-notation) |

```{eval-rst}
.. autoclass:: kilojoule.Index

.. autofunction:: kilojoule.tensor
```

## Vector calculus

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.grad()` | the gradient of a scalar field | [Vector calculus](../matrices.md#vector-calculus) |
| `kj.div()` | the divergence of a vector field | [Vector calculus](../matrices.md#vector-calculus) |
| `kj.curl()` | the curl of a vector field | [Vector calculus](../matrices.md#vector-calculus) |
| `kj.laplacian()` | the Laplacian of a field | [Vector calculus](../matrices.md#vector-calculus) |
| `kj.Cartesian`, `kj.Cylindrical`, `kj.Spherical` | the coordinates the operators are written in | [Coordinates](../matrices.md#coordinates) |

```{eval-rst}
.. autofunction:: kilojoule.grad

.. autofunction:: kilojoule.div

.. autofunction:: kilojoule.curl

.. autofunction:: kilojoule.laplacian

.. autoclass:: kilojoule.Cartesian

.. autoclass:: kilojoule.Cylindrical

.. autoclass:: kilojoule.Spherical
```
