---
title: Conduction on a grid
status: draft
updated: 2027-01-01
---

# Conduction on a grid

`kj.conduction.Grid` solves two-dimensional conduction by finite differences, steady or transient. You describe the shape, the material and the boundaries; the grid writes every node's energy balance, solves them, and gives the temperatures and the heat rate through each boundary, all with units.

The solver takes the heat equation as it's written where the temperature changes with time and in one direction only, as in a wall, a long cylinder or a sphere, and where it's steady in a rectangle or a cylinder. With constant properties it derives the exact solution: see [Partial differential equations](solver.md#partial-differential-equations) and [Steady fields](solver.md#steady-fields). It also solves a rectangle or a short cylinder that changes with time, exactly where its sides are insulated or at one temperature and numerically otherwise: see [Fields that change with time](solver.md#fields-that-change-with-time). The grid here is for other shapes, and for writing out each node's energy balance.

```python
import kilojoule as kj
from kilojoule.symbols import *

W_o, W_i = Quantity(600, 'mm'), Quantity(200, 'mm')
grid = kj.conduction.Grid(width=W_o, height=W_o, dx=Quantity(50, 'mm'), k=Quantity(1.0, 'W/m/K'))
grid.remove(lambda x, y: (abs(x - W_o/2) < W_i/2) & (abs(y - W_o/2) < W_i/2))  # the flue
flue = grid.fix(Quantity(250, 'degC'), 'inside')
outside = grid.fix(Quantity(40, 'degC'), 'outside')
grid.solve()
flue.heat_rate      # (1354 ± 77) W/m, into the wall
grid.plot()
```

## What the grid is

A grid is a rectangle `width` by `height`, divided into square elements `dx` on a side, with a node at each corner. Each element passes heat along its four edges, with a conductance $k\thinspace (\Delta x/2)/\Delta x = k/2$ per unit depth on each. A node inside the material therefore links to each of its four neighbors with $k$, and its energy balance is the familiar

$$T_{m+1,n} + T_{m-1,n} + T_{m,n+1} + T_{m,n-1} - 4T_{m,n} = 0$$

A node on a surface links to its neighbors along the surface with $k/2$, and gets convection or a heat flux over half of each surface edge next to it: the usual finite-difference equations, for a plane surface, an internal corner and an external corner alike. `kj.formulas.finite_difference_node` shows those equations one at a time; the grid writes them for every node at once.

An element's heat capacity, $\rho c_p\thinspace\Delta x^2$, and the heat generated in it go a quarter to each of its corners.

Heat rates are per unit depth (W/m), positive into the material.

## Building one

| Call | What it does |
| --- | --- |
| `Grid(width, height, dx, k, rho=None, c_p=None, origin=None)` | The rectangle of material. `width` and `height` must be whole numbers of `dx`. `rho` and `c_p` are needed only for a transient. `origin` is the lower left corner's `(x, y)`, default `(0, 0)`. |
| `remove(where)` | Takes away the elements whose centers `where(x, y)` holds for: a flue, a notch, an L shape. Their edges become surfaces. |
| `material(where, k=, rho=, c_p=)` | Other properties for the elements `where` picks: a second material. |
| `generation(q_dot, where=None)` | Heat generated per unit volume, everywhere or where `where` holds. |
| `fix(T, where)` | Holds the nodes `where` picks at temperature `T`. |
| `convection(h, T_inf, where)` | Convection on the surfaces `where` picks. |
| `heat_flux(q, where)` | A heat flux into the material on the surfaces `where` picks. |

A surface given nothing is insulated, as a plane of symmetry is.

`where` is one of:

- a side's name: `"left"`, `"right"`, `"bottom"`, `"top"`, `"outside"` (all four), or `"inside"` (the surfaces of what was removed);
- a list of names, `["top", "right"]`;
- a function of `x` and `y`, which get quantities in `dx`'s units: `lambda x, y: y > Quantity(100, 'mm')`. For `fix` it picks nodes; for `convection` and `heat_flux` it picks the surface edges with both ends where it holds.

If two `fix` calls pick the same node, the later one holds it.

## Results

| | |
| --- | --- |
| `solve()` | Solves for the steady temperatures and returns them. |
| `T` | The latest temperatures: a 2-D array, `T[j, i]` at `x[i]`, `y[j]`, as `contourf(x, y, T)` takes it; `nan` where there's no material. In the units of the first temperature given (°C here). |
| `x`, `y` | The nodes' coordinates, in `dx`'s units. |
| `boundary.heat_rate` | The heat a boundary passes into the material per unit depth; `fix`, `convection` and `heat_flux` return the boundary. `grid.heat_rate(where)` adds up the boundaries given on a side or a list of sides, whether each side was given by itself, in a list or as `"outside"`: `grid.heat_rate("right")`. Where two sides of one fixed temperature meet, the node on the corner counts half for each, so the sides of a boundary add up to the whole of it. |
| `dt_max` | The explicit method's longest stable time step, for the values as they were given. |
| `unknown_count` | How many nodes' temperatures are unknown. |
| `plot(ax=None, levels=None, nodes=True)` | Filled contours of `T`, with the nodes as dots; returns the axes. |

In steady state, the heat rates of all the boundaries add up to minus the heat generated. Each node's equation is an energy balance, so they agree on any grid, right or wrong. Whether the grid is fine enough is a separate question: halve `dx` until the answer stops changing.

## Uncertainty

The temperatures and the heat rates carry the [uncertainty](uncertainty.md) of what the grid was given: a value with an uncertainty, or one typed with decimals, as the conductivity `1.0` is above. Here the brick's conductivity is known to 10 % and the flue gas's temperature to 10 °C:

```python
k = Quantity(1.0, 'W/m/K', uncertainty=0.1)
T_flue = Quantity(250, 'degC', uncertainty=10)
grid = kj.conduction.Grid(width=W_o, height=W_o, dx=Quantity(50, 'mm'), k=k)
grid.remove(lambda x, y: (abs(x - W_o/2) < W_i/2) & (abs(y - W_o/2) < W_i/2))
flue = grid.fix(T_flue, 'inside')
outside = grid.fix(Quantity(40, 'degC'), 'outside')
grid.solve()
flue.heat_rate                          # (1.35 ± 0.15)e+03 W/m
grid.T[6, 2]                            # (134.9 ± 4.5) °C, midway through the left wall
flue.heat_rate.uncertainty_budget()     # the conductivity is 81.5 % of it, the flue's temperature the rest
```

The conductivity changes the heat rate but no temperature here, since both surfaces are held: the temperatures' uncertainty is all from the flue's.

- **How it's found.** The grid is solved again with each uncertain value raised and lowered by its uncertainty, and half the difference is that value's part in each temperature and heat rate. It's done the first time one of them is read.
- **What counts.** The properties, the heat generated, the boundaries' values, the starting temperature, and the grid's width and height. `dx` and the times are choices, so they're exact.
- **A size where a function picks a region.** The function's numbers don't change when the width does, so nothing says how the region would. The width and the height are then taken as exact, and a warning says so if you gave one an uncertainty.
- **What takes time.** A transient is solved twice more for each uncertain value. `%%kilojoule --uncertainty quick` leaves that out, as it does [the others that take time](uncertainty.md#the-ones-that-take-time).
- **What the ± leaves out.** The grid's own error, from elements that aren't small enough. Halve `dx` to see it.

## Transient

```python
grid = kj.conduction.Grid(width=Quantity(40, 'mm'), height=Quantity(20, 'mm'), dx=Quantity(2.5, 'mm'),
                          k=Quantity(1.5, 'W/m/K'), rho=Quantity(2000, 'kg/m^3'), c_p=Quantity(0.85, 'kJ/kg/K'))
grid.convection(Quantity(35, 'W/m^2/K'), Quantity(260, 'degC'), ['top', 'right'])
grid.dt_max                        # the explicit method's longest stable step
result = grid.transient(Quantity(20, 'degC'), dt=Quantity(1, 's'), t_end=Quantity(30, 'min'),
                        method='explicit')
result.t, result.T                 # times, and one 2-D array of temperatures per time
result.at(0, 0)                    # node (i, j) = (0, 0) at every time
```

`T_initial` is one temperature, or an array with one per node. `method` is `"implicit"` (the default) or `"explicit"`:

- **Explicit** evaluates every flux at the old time, so each step needs no equations solved. It is stable only for time steps up to `dt_max`, each free node's heat capacity over the sum of its conductances. Above that it warns and goes on, and its errors grow: worth seeing once.
- **Implicit** evaluates the fluxes at the new time. Each step solves a linear system, and any time step is stable; it is only as accurate as the step allows.

A grid one element high is two rows of nodes, so it serves for one-dimensional problems too. The link between its rows makes `dt_max` somewhat stricter than the one-dimensional limit.
