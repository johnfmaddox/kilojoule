---
title: Matrices, vectors, index notation and vector calculus
status: draft
updated: 2026-12-29
---

# Matrices, vectors, index notation and vector calculus

`kj.vector` and `kj.matrix` make vectors and matrices with units. A `%%kilojoule` line shows them in matrix notation, and the [solver](solver.md) takes a matrix equation as it's written:

```python
%%kilojoule --solve
K = kj.matrix([[2, -1], [-1, 2]], 'kN/mm')
F = kj.vector([3, 0], 'kN')
K @ d == F
```

> [!example] Output
>
> $$\boldsymbol{K} = \begin{pmatrix}2 & -1\\
> -1 & 2\end{pmatrix}\ \mathrm{kN/mm}$$
>
> $$\boldsymbol{F} = \begin{pmatrix}3\\
> 0\end{pmatrix}\ \mathrm{kN}$$
>
> $$\boldsymbol{K}\thinspace\boldsymbol{d} = \boldsymbol{F}$$
>
> **Solved** line 4 for $\boldsymbol{d}$, as a linear system:
>
> $$\boldsymbol{d} = \begin{pmatrix}2\\
> 1\end{pmatrix}\ \mathrm{mm}$$
>
> **Checked** line 4 by putting the solution back in. Each side is worked out by itself, and ✓ means they agree:
>
> $$\boldsymbol{K}\thinspace\boldsymbol{d} = \boldsymbol{F}$$
>
> $$\begin{pmatrix}3\\
> 0\end{pmatrix}\ \mathrm{kN} = \begin{pmatrix}3\\
> 0\end{pmatrix}\ \mathrm{kN} \quad ✓$$

`@` is Python's matrix product. `*` multiplies element by element, as it does for any array. [Index notation](#index-notation), $\sigma_{ij}\thinspace n_j$, is written with indices: `sigma[i, j]*n[j]`. [Vector calculus](#vector-calculus), $\nabla T$, has functions: `kj.grad(T, xy)`.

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
| `K @ d` | $\boldsymbol{K}\thinspace\boldsymbol{d}$ |
| `d @ K @ d` | $\boldsymbol{d}^{\mathsf{T}} \boldsymbol{K}\thinspace\boldsymbol{d}$ |
| `K.T` | $\boldsymbol{K}^{\mathsf{T}}$ |
| `kj.inv(K)` | $\boldsymbol{K}^{-1}$ |
| `kj.det(K)` | $\left\lvert \boldsymbol{K} \right\rvert$ |
| `kj.norm(F)` | $\lVert \boldsymbol{F} \rVert$ |
| `kj.dot(a, b)`, or `a @ b` | $\boldsymbol{a} \cdot \boldsymbol{b}$ |
| `kj.cross(r, F)` | $\boldsymbol{r} \times \boldsymbol{F}$ |
| `d[0]`, `K[0, 1]` | $d_0$, $K_{0,1}$ |

NumPy's own functions (`np.linalg.inv`, `np.linalg.solve`, `np.cross` and so on) are shown the same way. A vector is shown as a column, and one with more than 10 elements as a transposed row.

Three settings change how they are written:

| Setting | Values |
| --- | --- |
| `display.vectors` | `"bold"` (default), $\boldsymbol{K}\thinspace\boldsymbol{d}$; `"arrow"`, $\boldsymbol{K}\thinspace\vec{d}$; `"plain"`, $K\thinspace d$. An element's symbol, $d_0$, is plain in each |
| `display.index_start` | `0` (default), or `1` to show `d[0]` as $d_1$, as most textbooks number them. The code still counts from 0 |
| `display.vector_form` | `"column"` (default), or `"ijk"` to write a vector of two or three elements as its components along $\mathbf{i}$, $\mathbf{j}$ and $\mathbf{k}$ |

```python
kj.setup("thermo", display={"vectors": "arrow", "index_start": 1})
```

### Unit vectors

Statics and dynamics write a vector as a sum of its components. `display.vector_form` set to `"ijk"` does that for a notebook, and `%%kilojoule --unit-vectors` for one cell (`--no-unit-vectors` gives the columns back):

```python
%%kilojoule --unit-vectors
omega = kj.vector([0, 0, 2.0], "rad/s")
r_BA = kj.vector([0.3, -0.4, 0.0], "m")
v_B = kj.cross(omega, r_BA)
```

> [!example] Output
>
> $$\boldsymbol{\omega} = 2.0\thinspace\mathbf{k}\ \frac{\mathrm{rad}}{\mathrm{s}} \qquad \boldsymbol{r}_{\mathrm{BA}} = \left\lbrace 0.3\thinspace\mathbf{i} - 0.4\thinspace\mathbf{j} \right\rbrace\ \mathrm{m}$$
>
> $$\boldsymbol{v}_{B} = \boldsymbol{\omega} \times \boldsymbol{r}_{\mathrm{BA}} = 2.0\thinspace\mathbf{k}\ \frac{\mathrm{rad}}{\mathrm{s}} \times \left\lbrace 0.3\thinspace\mathbf{i} - 0.4\thinspace\mathbf{j} \right\rbrace\ \mathrm{m} = \left\lbrace 0.8\thinspace\mathbf{i} + 0.6\thinspace\mathbf{j} \right\rbrace\ \frac{\mathrm{m}}{\mathrm{s}}$$

- A component of 0 is left out, and a vector of zeros is written 0.
- A component that is a sum, or a value shown with its ±, is in parentheses.
- A vector of four or more elements, one whose elements have units of their own, and any vector on a line with a matrix in it stay columns: $\boldsymbol{K}\thinspace\boldsymbol{d}$ is a matrix times a column.

### Vectors that change with time

The elements of a vector can be functions of a [variable](solver.md#differential-equations). Its derivative is taken element by element, so a position gives a velocity and an acceleration, and `kj.norm` of it is a function too:

```python
%%kilojoule --unit-vectors
t = kj.Variable("s")
r = kj.vector([Quantity(2.0, "m/s")*t, Quantity(1.0, "m/s^2")*t**2])
v = kj.d(r)/kj.d(t)
a = kj.d(r, 2)/kj.d(t)**2
speed = kj.norm(v)
v_2 = kj.at(v, t=Quantity(2.0, "s"))
```

> [!example] Output
>
> $$\boldsymbol{v} = \frac{\mathrm{d} \boldsymbol{r}}{\mathrm{d} t} = \left\lbrace 2.0\thinspace\mathbf{i} + 2.0\thinspace t\thinspace\mathbf{j} \right\rbrace\ \frac{\mathrm{m}}{\mathrm{s}} \qquad \boldsymbol{a} = \frac{\mathrm{d}^{2} \boldsymbol{r}}{\mathrm{d} t^{2}} = 2.0\thinspace\mathbf{j}\ \frac{\mathrm{m}}{\mathrm{s}^{2}}$$

## Matrix equations

An undefined name multiplied by a known matrix is a vector to solve for. Its size comes from the matrix, and its units from the rest of the equation. Declare it to choose its units, or to give a starting guess:

```python
d = Unknown('mm', size=2)
X = Unknown('mm/kN', size=(2, 2))   # a matrix
```

A vector can have both known and unknown elements. Here a bar is fixed at one end, so its displacement is 0 there and the force is the reaction:

```python
%%kilojoule --solve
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
- A vector of unknown functions makes a system of differential equations, `kj.d(X)/kj.d(t) == A @ X` (see [Written with vectors](solver.md#written-with-vectors)).

## Index notation

`kj.Index` names the indices. An index that's in a product twice is summed over (Einstein's convention), and any other is free:

```python
%%kilojoule
i, j, k = kj.Index("i j k")
delta = kj.kronecker
sigma = kj.tensor([[80, 30, 0], [30, 40, 0], [0, 0, 0]], 'MPa')
n = kj.vector([0.6, 0.8, 0])
t[i] = sigma[i, j]*n[j]
sigma_m = sigma[k, k]/3
s[i, j] = sigma[i, j] - sigma_m*delta[i, j]
```

> [!example] Output
>
> $t_i = \sigma_{ij}\thinspace n_j$, with the numbers substituted, and
>
> $$\begin{pmatrix}72\\
> 50\\
> 0\end{pmatrix}_i\ \mathrm{MPa}$$
>
> $\sigma_m = \dfrac{\sigma_{kk}}{3} = 40\ \mathrm{MPa}$
>
> $s_{ij} = \sigma_{ij} - \sigma_m\thinspace\delta_{ij}$, and its matrix

- `t[i] = …` makes the whole array `t`, new each time the line runs. The indices on the left are the free indices on the right.
- With no free index left, the expression is an ordinary quantity: `sigma[k, k]`, `sigma[i, j]*sigma[i, j]`.
- A number can stand for an index: `sigma[i, 0]` is the first column.
- With numbers only, `sigma[0, 1]` is an element of the array, as before.

| Written | Shown | |
| --- | --- | --- |
| `kj.tensor([[…], […]], 'MPa')` | the array | an array of any number of dimensions, from nested lists |
| `kj.kronecker[i, j]` | $\delta_{ij}$ | 1 where $i = j$, else 0 |
| `kj.levi_civita[i, j, k]` | $\varepsilon_{ijk}$ | 1, −1 or 0: `kj.levi_civita[i, j, k]*r[j]*F[k]` is $\boldsymbol{r} \times \boldsymbol{F}$ |

Give either symbol a short name, as with `delta` above. The Kronecker delta takes its size from the arrays it's used with. With none to take it from, it's 3 by 3.

An array of three or more dimensions, such as the stiffness $C_{ijkl}$, is shown by its symbol alone, or by its size where it's made.

### Equations

A `==` between two expressions with the same free indices is a check, or an equation for the solver:

```python
%%kilojoule --solve
K[i, j]*d[j] == F[i]
```

An undefined `d` gets its size from the other arrays with its index, and its units from the equation, as it does in `K @ d == F`. An array whose size nothing else gives has to be declared: `tau = Unknown('MPa', size=(2, 2))`.

### Writing the sums out

`#[expand]` adds each element's sum, with its numbers:

```python
t[i] = sigma[i, j]*n[j]   #[expand]
```

> [!example] Output
>
> $t_i = \sigma_{ij}\thinspace n_j$ and its matrices, then
>
> $t_0 = \sigma_{0,0}\thinspace n_0 + \sigma_{0,1}\thinspace n_1 + \sigma_{0,2}\thinspace n_2 = 80\ \mathrm{MPa}\cdot 0.6 + 30\ \mathrm{MPa}\cdot 0.8 + 0\ \mathrm{MPa}\cdot 0 = 72\ \mathrm{MPa}$
>
> and the same for $t_1$ and $t_2$

Terms that $\delta_{ij}$ or $\varepsilon_{ijk}$ makes 0 are left out. With `display.index_start` 1 the elements are numbered from 1. A line with more than 100 terms isn't written out, with a warning.

### In plain Python

`t[i] = …` can only fill an array that exists already, so make a new one with `kj.tensor`, giving the indices in the order of the array's dimensions:

```python
t = kj.tensor(sigma[i, j]*n[j], i)
C = kj.tensor(lam*delta[i, j]*delta[k, l], i, j, k, l)
```

`kj.solve("K[i, j]*d[j] == F[i]")` takes an equation as text.

### What's an error

- An index in one product three times, or terms with different free indices.
- An index that takes a different number of values in two arrays.
- `t = sigma[i, j]*n[j]`, with a free index and none on the left. The message gives the form to write.
- `sigma[i, j]**2`: write `sigma[i, j]*sigma[i, j]`.
- `T[i] = …` where `T` is a table's column. Use another name.
- A plain NumPy array with an index. Make it a tensor first, `A = kj.tensor(A)`.

### Derivatives

`kj.d(V[i])/kj.d(X[j])` is $\partial V_i/\partial X_j$, with `X` the coordinates, `X = kj.Cartesian(x, y)` (see [Vector calculus](#vector-calculus)). An index in both is summed:

| Written | Shown |
| --- | --- |
| `kj.d(V[i])/kj.d(X[i]) == 0` | $\dfrac{\partial V_i}{\partial X_i} = 0$ |
| `a[i] = V[j]*kj.d(V[i])/kj.d(X[j])` | $a_i = V_j\thinspace\dfrac{\partial V_i}{\partial X_j}$ |
| `D[i, j] = (kj.d(V[i])/kj.d(X[j]) + kj.d(V[j])/kj.d(X[i]))/2` | $D_{ij} = \dfrac{1}{2}\left(\dfrac{\partial V_i}{\partial X_j} + \dfrac{\partial V_j}{\partial X_i}\right)$, as one fraction |

There's no difference between upper and lower indices ($A^i{}_ j$): the components are Cartesian.

## Vector calculus

`kj.grad`, `kj.div`, `kj.curl` and `kj.laplacian` take a field and its coordinates:

```python
%%kilojoule
x = kj.Variable('m')
y = kj.Variable('m')
xy = kj.Cartesian(x, y)
T = Quantity(300, 'K') + a*x**2 + 2*a*x*y
q = -k*kj.grad(T, xy)
e = kj.div(q, xy)
```

| Written | Shown | Gives |
| --- | --- | --- |
| `kj.grad(T, xy)` | $\nabla T$ | a vector |
| `kj.div(q, xy)` | $\nabla \cdot \boldsymbol{q}$ | a scalar. Of a tensor, the vector $\partial \sigma_{ji}/\partial x_j$ |
| `kj.curl(V, xy)` | $\nabla \times \boldsymbol{V}$ | a vector of three components, whatever the number of coordinates |
| `kj.laplacian(T, xy)` | $\nabla^2 T$ | a scalar, or a vector for a vector field |
| `V @ kj.grad(T, xy)` | $\boldsymbol{V} \cdot \nabla T$ | a scalar |

A field is an expression of the variables, such as `T` above, or an unknown function of them. A vector field is a `kj.vector` with a component for each coordinate given.

### Coordinates

| System | Coordinates |
| --- | --- |
| `kj.Cartesian(x, y, z)` | or `(x, y)`, or `(x)` |
| `kj.Cylindrical(r, theta, z)` | or `(r)`, `(r, theta)`, or `(r, z=z)` |
| `kj.Spherical(r, theta, phi)` | or `(r)`, `(r, theta)`; θ is measured from the z axis, and φ around it |

- Leave a coordinate out if nothing depends on it and the field has no component along it.
- The angles are in `'rad'` or `'deg'`. A gradient's component along an angle is $\frac{1}{r}\frac{\partial T}{\partial \theta}$, in K/m.
- The components of a vector are along the coordinates' own directions: $V_r$, $V_\theta$, $V_z$.
- The coordinates are always given, since the same field has different derivatives in different systems.

### Written out

`#[expand]` adds the operator written out in its coordinates:

```python
L = kj.laplacian(T, kj.Cylindrical(r, theta, z))   #[expand]
```

> [!example] Output
>
> $L = \nabla^2 T = \dfrac{1}{r}\dfrac{\partial}{\partial r}\left(r\thinspace\dfrac{\partial T}{\partial r}\right) + \dfrac{1}{r^2}\dfrac{\partial^2 T}{\partial \theta^2} + \dfrac{\partial^2 T}{\partial z^2}$, and its value

The Laplacian of a vector and the divergence of a tensor stay as they are.

### At a point, and for a plot

`kj.at` takes a value for each variable:

```python
q_1 = kj.at(q, x=1*m, y=50*cm)
```

With arrays it gives arrays, for a contour or a quiver plot. A vector's components come first: `kj.at(q, x=X, y=Y)[0]` is $q_x$ at each point.

`kj.Integral(f, y)` of a field of x and y is its antiderivative in y with x held, an expression of both, and `np.arctan2(y, x)` is the angle of the point (x, y). A velocity field has a tool of its own, [`kj.flow.Field`](flow.md), which finds its stream function, vorticity and acceleration and draws its streamlines.

### Equations

`kj.div(V, xy) == 0` checks a known field, everywhere at once. With one coordinate, an unknown field is solved as [any differential equation](solver.md#differential-equations) is:

```python
%%kilojoule --solve
r = kj.Variable('m')
rod = kj.Cylindrical(r)
T = Unknown('degC', of=r)
k*kj.laplacian(T, rod) + qdot == 0
kj.at(r*kj.d(T)/kj.d(r), r=0) == 0
T(R) == T_s
```

An undefined `T` in `kj.grad(T, xy)` or `kj.laplacian(T, xy)` is made a function of the coordinates. With two coordinates, `kj.laplacian(T, xy) == 0` and a condition on each side is [a steady field](solver.md#steady-fields), which is solved in a rectangle or a cylinder:

```python
%%kilojoule --solve
x, y = kj.Variable('m'), kj.Variable('m')
xy = kj.Cartesian(x, y)
kj.laplacian(T, xy) == 0
T(x=x_0, y=y) == T_1
T(x=L, y=y) == T_1
T(x=x, y=y_0) == T_1
T(x=x, y=W) == T_2
```

For steady conduction in other shapes, use [`kj.conduction.Grid`](conduction.md).

## Not supported yet

- The [optimizer](optimizer.md) can't solve a matrix equation for each trial of the design variables, and says so.
- A field in three dimensions, or in two dimensions and time. The solver solves a steady one in two dimensions, and one that changes with time and in one direction (see [Partial differential equations](solver.md#partial-differential-equations)).
- The operators on a function the solver found numerically. Use `kj.d(T)/kj.d(r)` for its derivative.
- The comma notation for a derivative, $\sigma_{ij,j}$: write $\partial \sigma_{ij}/\partial x_j$.
- A name that's a table's column, such as `u` or `T`, can't be an undefined vector. Declare it first, or use another name.
