---
title: Dimensional analysis
status: draft
updated: 2026-12-31
---

# Dimensional analysis

`kj.dimensional.pi_groups` finds the dimensionless groups of a problem's variables, by the Buckingham Pi theorem, and names the familiar ones.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

The drag of a sphere depends on the fluid's density and viscosity, its speed, and the sphere's diameter. Give each variable with its units:

```python
groups = kj.dimensional.pi_groups({'F': 'N', 'rho': 'kg/m^3', 'V': 'm/s', 'D': 'm', 'mu': 'Pa*s'},
                                  repeating=['rho', 'V', 'D'])
groups
```

<!-- kj:output -->
> [!example] Output
>
> | Group | | Is |
> | --- | --- | --- |
> | $\Pi_1$ | $\frac{F}{\rho\thinspace V^{2}\thinspace D^{2}}$ | force coefficient, as a drag or lift coefficient is |
> | $\Pi_2$ | $\frac{\mu}{\rho\thinspace V\thinspace D}$ | 1 over the Reynolds number |
<!-- kj:end -->

Five variables with three independent dimensions make two groups, so the drag coefficient depends on the Reynolds number alone: one curve in place of a table over four variables.

## The groups

![A prototype and its model: geometrically alike, they behave alike where their dimensionless groups are equal](../kilojoule/formulas/fluids/figures/model_and_prototype.svg)

`pi_groups` takes a dictionary of the variables, each with its units as text, or as a quantity whose units are taken. The first is usually the one the others determine.

The repeating variables are the ones every group is built from: as many as the rank of the dimensional matrix, with independent dimensions among them. Each other variable is multiplied by powers of them that cancel its dimensions, which makes one group for each. Name them with `repeating=`, or leave it out to have the first such set among the variables after the first. A different choice gives different groups, each a product of powers of these.

| Result | What it is |
| --- | --- |
| `groups.count`, `len(groups)` | how many groups there are |
| `groups.rank` | the rank of the dimensional matrix |
| `groups.matrix`, `groups.dimensions` | the matrix, a row for each base dimension, and those dimensions' letters |
| `groups.repeating` | the repeating variables |
| `groups[0]` | a group: `.expression`, `.latex`, `.powers`, `.name` |

A line that ends in the groups shows the steps: the dimensional matrix, its rank, the count by the theorem, and each group.

```python
%%kilojoule
groups
```

<!-- kj:output -->
> [!example] Output
>
> **Dimensional analysis.** Each variable's dimensions, as the power of each base dimension in it, make the dimensional matrix:
>
> | | F | rho | V | D | mu |
> | --- | --- | --- | --- | --- | --- |
> | M | 1 | 1 | 0 | 0 | 1 |
> | L | 1 | -3 | 1 | 1 | -1 |
> | T | -2 | 0 | -1 | 0 | -1 |
>
> Its rank is 3: that many of the variables' dimensions are independent. By the Buckingham Pi theorem, the variables make as many dimensionless groups as there are variables beyond the rank:
>
> Buckingham $\Pi$ theorem (Buckingham, 1914):
>
> $$
> \begin{aligned}
>   k &=  n - r 
> \end{aligned}
> $$
>
> where $k$ is the number of independent dimensionless groups, $n$ is the number of variables, and $r$ is the rank of the dimensional matrix. A relation among $n$ variables can be written as a relation among the $k$ groups alone, whatever the relation is. The rank is the number of base dimensions the variables have among them, unless some of those dimensions only occur together. A model and its prototype behave alike where their groups are equal.
>
> Buckingham $\Pi$ theorem (Buckingham, 1914):
>
> $$
> \begin{aligned}
>   k &=   5 - 3   = 2 
> \end{aligned}
> $$
>
> where $k$ is the number of independent dimensionless groups. A relation among $n$ variables can be written as a relation among the $k$ groups alone, whatever the relation is. The rank is the number of base dimensions the variables have among them, unless some of those dimensions only occur together. A model and its prototype behave alike where their groups are equal.
>
> The repeating variables, rho, V, D, have all 3 independent dimensions among them and make no group by themselves. Each other variable is multiplied by powers of them, chosen so that every base dimension cancels:
>
> | Group | | Is |
> | --- | --- | --- |
> | $\Pi_1$ | $\frac{F}{\rho\thinspace V^{2}\thinspace D^{2}}$ | force coefficient, as a drag or lift coefficient is |
> | $\Pi_2$ | $\frac{\mu}{\rho\thinspace V\thinspace D}$ | 1 over the Reynolds number |
>
> The relation among the variables is then a relation among the groups alone: one of them is a function of the others. A model and its prototype behave alike where their groups are equal.
<!-- kj:end -->

A group is named where its form is a familiar one, whatever the variables are called: the Reynolds, Froude, Weber, Strouhal, Euler, Bond and capillary numbers, force, power, flow and torque coefficients, and a ratio of lengths. The inverse of one is named as that. `print(groups.table())` gives the matrix and the groups as text:

```python
pump = kj.dimensional.pi_groups({'P': 'W', 'rho': 'kg/m^3', 'N': '1/s', 'D': 'm', 'Q': 'm^3/s', 'mu': 'Pa*s'},
                                repeating=['rho', 'N', 'D'])
print(pump.table())
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> Groups(6 variables, rank 3, 3 groups)
> | | P | rho | N | D | Q | mu |
> | --- | --- | --- | --- | --- | --- | --- |
> | M | 1 | 1 | 0 | 0 | 0 | 1 |
> | L | 2 | -3 | 0 | 1 | 3 | -1 |
> | T | -3 | 0 | -1 | 0 | -1 | -1 |
> rank 3: 6 variables less 3 is 3 groups
> Pi_1 = P/(rho*N**3*D**5)   (power coefficient)
> Pi_2 = Q/(N*D**3)   (flow coefficient)
> Pi_3 = mu/(rho*N*D**2)   (1 over the Reynolds number)
> ```
<!-- kj:end -->

## A model and its prototype

A model behaves as its prototype does where their groups are equal. `group.value(...)` is a group's value for values of its variables, and `group.solve(name, like=..., ...)` is the value of one variable that gives the group a value.

A tenth-scale model of a 2 m body that moves through air at 30 m/s is tested in water. For the same Reynolds number:

```python
reynolds = groups[1]
Pi_prototype = reynolds.value(rho=Quantity(1.2, 'kg/m^3'), V=Quantity(30, 'm/s'), D=Quantity(2, 'm'), mu=Quantity(18, 'uPa*s'))
V_model = reynolds.solve('V', like=Pi_prototype, rho=Quantity(998, 'kg/m^3'), D=Quantity(20, 'cm'), mu=Quantity(1, 'mPa*s'))
print(V_model.to('m/s'))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> (20.04 ± 0.94) m/s
> ```
<!-- kj:end -->

With the speeds known, the other group turns a force measured on the model into the prototype's, since the force coefficients are equal too.

## Not here yet

- Choosing among the possible sets of groups, or changing from one set to another.
- Fitting a relation among the groups to measurements. [`#[fit]`](solver.md) does it for any equation.
