---
title: Flow fields and compressible flow
updated: 2026-12-31
---

# Flow fields and compressible flow

The velocity field of a flow in a plane, the potential flows that add up to the flow around a body, and the tools of compressible flow: shocks, fans, nozzles and ducts.

## Flow fields

[Flow fields and potential flow](../flow.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.flow.Field` | a plane flow from its velocity, stream function or potential: `.psi`, `.phi`, `.vorticity`, `.acceleration`, `.stagnation_points()`, `.streamline()`, `.pressure()`, `.plot()` | [A field](../flow.md#a-field) |
| `kj.flow.Streamline`, `kj.flow.Pathline` | a streamline through a point, and a particle's path or a streak of dye | [Streamlines](../flow.md#streamlines) |
| `kj.flow.uniform`, `source`, `sink`, `vortex`, `doublet`, `corner` | potential flows, each a field, which add | [Potential flows](../flow.md#potential-flows) |
| `kj.flow.HalfBody`, `kj.flow.Oval`, `kj.flow.Cylinder` | three sums of them, with their bodies' dimensions and a cylinder's lift | [A half body](../flow.md#a-half-body) |
| `kj.flow.Panels`, `kj.flow.naca4` | the flow around a body of any shape, by the panel method, and the outline of a NACA four-digit airfoil | [The panel method](../flow.md#a-body-of-any-shape-the-panel-method) |

```{eval-rst}
.. autoclass:: kilojoule.flow.Field
   :members: V, u, v, V_r, V_theta, speed, divergence, vorticity, rotation, is_incompressible, is_irrotational, psi, phi, acceleration, strain_rate, shear_strain_rate, at, stagnation_points, streamline, pathline, streakline, flow_rate, circulation, pressure, pressure_coefficient, force, polar, cartesian, W, formulas, plot, steps

.. autoclass:: kilojoule.flow.Point

.. autoclass:: kilojoule.flow.Streamline
   :members: equation, points

.. autoclass:: kilojoule.flow.Pathline

.. autofunction:: kilojoule.flow.uniform

.. autofunction:: kilojoule.flow.source

.. autofunction:: kilojoule.flow.sink

.. autofunction:: kilojoule.flow.vortex

.. autofunction:: kilojoule.flow.doublet

.. autofunction:: kilojoule.flow.corner

.. autoclass:: kilojoule.flow.HalfBody
   :members: b, width, stagnation_point, surface, steps, table

.. autoclass:: kilojoule.flow.Oval
   :members: half_length, half_width, length, width, steps, table

.. autoclass:: kilojoule.flow.Cylinder
   :members: K, surface_velocity, surface_pressure_coefficient, stagnation_angle, lift, steps, table

.. autoclass:: kilojoule._panels.Panels
   :members: n, chord, x, y, V_t, C_p, sigma, gamma, circulation, C_l, C_l_pressure, C_d_pressure, C_m, lift, velocity, formulas, plot, plot_pressure, steps, table

.. autofunction:: kilojoule._panels.naca4
```

## Compressible flow

[Compressible flow](../compressible.md) is the guide. Each tool's results are listed there; every one has `steps()`, `formulas` and `table()`.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.compressible.Flow` | a state of a gas flow with its stagnation values: `.T_0`, `.p_0`, `.V`, `.A_ratio`, `.at()` | [A state of a flow](../compressible.md#a-state-of-a-flow) |
| `kj.compressible.NormalShock` | a normal shock: `.Ma_2`, `.p_2`, `.T_2`, `.p_0_ratio`, `.plot()` | [A normal shock](../compressible.md#a-normal-shock) |
| `kj.compressible.ObliqueShock` | an oblique shock from its deflection or its angle: `.beta`, `.Ma_2`, `.theta_max`, `.plot()` | [An oblique shock](../compressible.md#an-oblique-shock) |
| `kj.compressible.Expansion` | a Prandtl-Meyer expansion fan: `.Ma_2`, `.p_ratio`, `.mu_1`, `.mu_2`, `.plot()` | [An expansion fan](../compressible.md#an-expansion-fan) |
| `kj.compressible.Cone` | the shock on a cone: `.beta`, `.Ma_surface`, `.p_surface_ratio` | [A cone](../compressible.md#a-cone) |
| `kj.compressible.Nozzle` | a nozzle at any back pressure: `.regime`, `.m_dot`, `.Ma_exit`, `.A_shock`, `.thrust`, `.plot()` | [A nozzle](../compressible.md#a-nozzle) |
| `kj.compressible.Fanno` | a duct with friction: `.Ma_2`, `.p_2`, `.L_star`, `.x_shock`, `.plot()` | [A duct with friction](../compressible.md#a-duct-with-friction) |
| `kj.compressible.Rayleigh` | a duct with heating: `.Ma_2`, `.T_2`, `.q_max`, `.plot()` | [A duct with heating](../compressible.md#a-duct-with-heating) |

```{eval-rst}
.. autoclass:: kilojoule.compressible.Flow
   :members: at, steps, table, formulas

.. autoclass:: kilojoule.compressible.NormalShock
   :members: steps, plot, table, formulas

.. autoclass:: kilojoule.compressible.ObliqueShock
   :members: steps, plot, table, formulas

.. autoclass:: kilojoule.compressible.Expansion
   :members: steps, plot, table, formulas

.. autoclass:: kilojoule.compressible.Cone
   :members: steps, table, formulas

.. autoclass:: kilojoule.compressible.Nozzle
   :members: regime, choked, steps, plot, table, formulas

.. autoclass:: kilojoule.compressible.Fanno
   :members: choked, steps, plot, table, formulas

.. autoclass:: kilojoule.compressible.Rayleigh
   :members: choked, steps, plot, table, formulas
```
