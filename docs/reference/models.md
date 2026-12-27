---
title: Conduction and radiation
updated: 2026-12-27
---

# Conduction and radiation

Two numerical models for problems a formula doesn't cover: conduction in two dimensions on a grid, and radiation between the surfaces of an enclosure.

## Conduction on a grid

[Conduction on a grid](../conduction.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.conduction.Grid` | a rectangle of material divided into square elements | [Building one](../conduction.md#building-one) |
| `.remove()`, `.material()`, `.generation()` | cut a shape out, change a region's material, generate heat | [Building one](../conduction.md#building-one) |
| `.fix()`, `.convection()`, `.heat_flux()` | the boundary conditions | [Building one](../conduction.md#building-one) |
| `.solve()`, `.T`, `.heat_rate()`, `.plot()` | the steady temperatures, and what's read from them | [Results](../conduction.md#results) |
| `.transient()`, `.dt_max` | temperatures in time, and the longest stable time step | [Transient](../conduction.md#transient) |

```{eval-rst}
.. autoclass:: kilojoule.conduction.Grid
   :members: x, y, nodes, remove, material, generation, fix, convection, heat_flux, unknown_count, solve, T, heat_rate, plot, dt_max, transient

.. autoclass:: kilojoule.conduction.Boundary
   :members: heat_rate

.. autoclass:: kilojoule.conduction.Transient
   :members: at
```

## Radiation in an enclosure

[Radiation in an enclosure](../radiation.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.radiation.Enclosure` | surfaces that exchange radiation with one another | [The surfaces](../radiation.md#the-surfaces) |
| `.surface()` | adds a surface: its area, emissivity, and temperature or heat rate | [The surfaces](../radiation.md#the-surfaces) |
| `.view_factor()` | sets the view factor from one surface to another | [View factors](../radiation.md#view-factors) |
| `.solve()`, `.T`, `.q`, `.J`, `.exchange()`, `.table()` | the solution, and what's read from it | [Results](../radiation.md#results) |
| `kj.radiation.view_factor()` | the view factor between two flat polygons | [View factors between polygons](../radiation.md#view-factors-between-polygons) |
| `kj.radiation.rectangle()`, `kj.radiation.area()` | a rectangle's corners, and a polygon's area | [View factors between polygons](../radiation.md#view-factors-between-polygons) |

```{eval-rst}
.. autoclass:: kilojoule.radiation.Enclosure
   :members: surface, view_factor, F, solve, T, q, J, exchange, table

.. autoclass:: kilojoule.radiation.Surface
   :members: T, q, J

.. autofunction:: kilojoule.radiation.view_factor

.. autofunction:: kilojoule.radiation.rectangle

.. autofunction:: kilojoule.radiation.area
```
