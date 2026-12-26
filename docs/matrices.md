---
title: Matrices and vectors
status: draft
updated: 2026-12-26
---

# Matrices and vectors

`kj.vector` and `kj.matrix` make vectors and matrices with units. A `%%showcalc` line shows them in matrix notation, and the [solver](solver.md) takes a matrix equation as it's written:

```python
%%showcalc --solve
K = kj.matrix([[2, -1], [-1, 2]], 'kN/mm')
F = kj.vector([3, 0], 'kN')
K @ d == F
```

> [!example] Output
> $K = \begin{pmatrix}2 & -1\\ -1 & 2\end{pmatrix}\ \mathrm{kN/mm}$
>
> $F = \begin{pmatrix}3\\ 0\end{pmatrix}\ \mathrm{kN}$
>
> $K\,d = F$, with the numbers substituted, and ✓
>
> **Solved** line 4 for $d$, as a linear system:
> $d = \begin{pmatrix}2\\ 1\end{pmatrix}\ \mathrm{mm}$

`@` is Python's matrix product. `*` multiplies element by element, as it does for any array.

## Making them

| Written | Gives |
| --- | --- |
| `kj.vector([3, 0], 'kN')` | a vector, in the units given |
| `kj.vector([3*kN, 0, F_3])` | a vector of quantities: a plain 0 takes the others' units |
| `kj.matrix([[2, -1], [-1, 2]], 'kN/mm')` | a matrix, a list for each row |
| `kj.vector(x)`, `kj.matrix(A)` | a vector or a matrix from an array you already have |

A `Quantity` holding a list, `Quantity([20, 30], 'degC')`, is still a list of values, shown in a row. Arithmetic on a vector gives a vector.

### Elements with different units

A beam's stiffness matrix has forces per length, forces and moments in it. Leave the units off, and each element keeps its own:

```python
K = kj.matrix([[12*EI/L**3, -6*EI/L**2],
               [-6*EI/L**2,  4*EI/L   ]])
F = kj.vector([-5*kN, 0*kN*m])
```

The units must fit one matrix, so that every product in a row can be added. If they don't, the error names the element.

## In notation

| Written | Shown |
| --- | --- |
| `K @ d` | $K\,d$ |
| `d @ K @ d` | $d^{\mathsf{T}} K\,d$ |
| `K.T` | $K^{\mathsf{T}}$ |
| `kj.inv(K)` | $K^{-1}$ |
| `kj.det(K)` | $\left\lvert K \right\rvert$ |
| `kj.norm(F)` | $\lVert F \rVert$ |
| `kj.dot(a, b)`, or `a @ b` | $a \cdot b$ |
| `kj.cross(r, F)` | $r \times F$ |
| `d[0]`, `K[0, 1]` | $d_0$, $K_{0,1}$ |

NumPy's own functions (`np.linalg.inv`, `np.linalg.solve`, `np.cross` and so on) are shown the same way. A vector is shown as a column, and one with more than 10 elements as a transposed row.

Two settings change the symbols:

| Setting | Values |
| --- | --- |
| `display.vectors` | `"plain"` (default); `"bold"`, $\boldsymbol{K}\,\boldsymbol{d}$; `"arrow"`, $\boldsymbol{K}\,\vec{d}$ |
| `display.index_start` | `0` (default), or `1` to show `d[0]` as $d_1$, as most textbooks number them. The code still counts from 0 |

```python
kj.setup("thermo", display={"vectors": "bold", "index_start": 1})
```

## Matrix equations

An undefined name multiplied by a known matrix is a vector to solve for. Its size comes from the matrix, and its units from the rest of the equation. Declare it to choose its units, or to give a starting guess:

```python
d = Unknown('mm', size=2)
X = Unknown('mm/kN', size=(2, 2))   # a matrix
```

A vector can have both known and unknown elements. Here a bar is fixed at one end, so its displacement is 0 there and the force is the reaction:

```python
%%showcalc --solve
d = kj.vector([0, Unknown('mm'), Unknown('mm')])
R_1 = Unknown('kN')
F = kj.vector([R_1, 0, 5*kN])
K @ d == F
```

This gives `d`, `F` and `R_1` together.

- An equation for one element, `d[0] == 2*mm`, or for all of them, `kj.norm(d) == 5*mm`, works with the matrix equations.
- A linear system is solved directly, whatever its size. Any other is solved as [the solver](solver.md#how-it-solves) solves scalar equations.
- With more equations than unknowns, the solver checks that they agree.
- A singular matrix is reported as one: the equations have no solution, or more than one.
- [`kj.solve`](solver.md#in-plain-python) takes a matrix equation as text: `kj.solve("K @ d == F")`.

## Not supported yet

- The [optimizer](optimizer.md) can't solve a matrix equation for each trial of the design variables, and says so.
- Index notation ($\sigma_{ij} n_j$) and vector calculus ($\nabla T$).
- A name that's a table's column, such as `u` or `T`, can't be an undefined vector. Declare it first, or use another name.
