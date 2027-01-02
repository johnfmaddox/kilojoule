---
title: Flow fields, compressible flow, pipes and channels
updated: 2026-12-31
---

# Flow fields, compressible flow, pipes and channels

The velocity field of a flow in a plane, the potential flows that add up to the flow around a body, the tools of compressible flow (shocks, fans, nozzles and ducts), pipe systems with their pumps, and open channels.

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

## Pipe systems

[Pipe systems](../pipes.md) is the guide. A solved system or network has `steps()`, `formulas` and `table()`.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.pipes.Pipe` | a length of round pipe with its fittings: `.head_loss()`, and `Pipe.sized()` for the diameter that carries a flow | [A pipe](../pipes.md#a-pipe) |
| `kj.pipes.Parallel` | pipes side by side between the same two points of a system | [In series and in parallel](../pipes.md#in-series-and-in-parallel) |
| `kj.pipes.Pump` | a pump by its curve: `.head()`, `.efficiency()`, `.at_speed()`, `.in_series()`, `.in_parallel()` | [A pump](../pipes.md#a-pump) |
| `kj.pipes.System` | a line of pipes solved at a flow rate, at a head, or with a pump: `.Q`, `.head`, `.power`, `.NPSH_available`, `.cavitates`, `.plot()`, `.plot_grade_lines()` | [A line of pipes](../pipes.md#a-line-of-pipes) |
| `kj.pipes.Network` | pipes that meet at junctions: `.reservoir()`, `.junction()`, `.pipe()`, `.solve()`, `.flows`, `.heads`, `.plot()` | [A network](../pipes.md#a-network) |
| `kj.pipes.Bend` | the force of the flow on a bend, a reducer or a nozzle: `.F_x`, `.F_y`, `.force`, `.direction`, `.p_out`, `.plot()` | [A bend](../pipes.md#a-bend) |

```{eval-rst}
.. autoclass:: kilojoule.pipes.Pipe
   :members: head_loss, sized, steps

.. autoclass:: kilojoule.pipes.Parallel

.. autoclass:: kilojoule.pipes.Pump
   :members: head, efficiency, shutoff_head, at_speed, in_series, in_parallel

.. autoclass:: kilojoule.pipes.System
   :members: solve, Q, head, head_loss, pressure_drop, fluid_power, power, efficiency, NPSH_available, NPSH_required, cavitates, flow_rates, velocities, reynolds_numbers, friction_factors, head_losses, curve, formulas, plot, plot_grade_lines, steps, table

.. autoclass:: kilojoule.pipes.Network
   :members: reservoir, junction, pipe, solve, flows, heads, head_losses, velocities, pressures, unbalanced, formulas, plot, steps, table

.. autoclass:: kilojoule.pipes.Bend
   :members: V_in, V_out, p_out, F_x, F_y, force, direction, formulas, plot, steps, table
```

## Open channels

[Open channels](../channels.md) is the guide. A channel and each of its results have `steps()`, `formulas` and `table()`.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.channels.Rectangle`, `Trapezoid`, `Triangle`, `Circle` | a channel's cross-section: `.area()`, `.wetted_perimeter()`, `.top_width()`, `.hydraulic_radius()`, `.hydraulic_depth()` | [A section](../channels.md#a-section) |
| `kj.channels.Channel` | a section, a flow rate, a roughness and a slope: `.normal_depth`, `.critical_depth`, `.kind`, `.at()`, `.alternate_depth()`, `.sequent_depth()`, `.jump()`, `.profile()`, `.plot()`, `.plot_section()` | [Normal and critical depths](../channels.md#normal-and-critical-depths) |
| `kj.channels.State` | the flow at a depth: `.V`, `.Fr`, `.E`, `.S_f`, `.M`, `.regime` | [The flow at a depth](../channels.md#the-flow-at-a-depth) |
| `kj.channels.Jump` | a hydraulic jump: `.y_2`, `.Fr_1`, `.head_loss`, `.power`, `.kind`, `.plot()` | [A hydraulic jump](../channels.md#a-hydraulic-jump) |
| `kj.channels.Profile` | a gradually varied flow's surface: `.kind`, `.length`, `.x`, `.y`, `.at()`, `.plot()`, `.steps()` | [Water surface profiles](../channels.md#water-surface-profiles) |

```{eval-rst}
.. autoclass:: kilojoule.channels.Section
   :members: area, wetted_perimeter, top_width, hydraulic_radius, hydraulic_depth

.. autoclass:: kilojoule.channels.Rectangle

.. autoclass:: kilojoule.channels.Trapezoid

.. autoclass:: kilojoule.channels.Triangle

.. autoclass:: kilojoule.channels.Circle

.. autoclass:: kilojoule.channels.Channel
   :members: normal_depth, critical_depth, critical_slope, minimum_specific_energy, kind, at, alternate_depth, sequent_depth, jump, profile, formulas, plot, plot_section, steps, table

.. autoclass:: kilojoule.channels.State
   :members: steps, formulas, table

.. autoclass:: kilojoule.channels.Jump
   :members: plot, steps, formulas, table

.. autoclass:: kilojoule.channels.Profile
   :members: at, plot, steps, formulas, table
```

## Liquids that aren't Newtonian

[Liquids that aren't Newtonian](../rheology.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.rheology.PowerLaw` | a fluid whose shear stress is a power of the shear rate: `.stress()`, `.apparent_viscosity()` | [The two fluids](../rheology.md#the-two-fluids) |
| `kj.rheology.Bingham` | a plastic that flows above a yield stress: `.stress()`, `.apparent_viscosity()` | [The two fluids](../rheology.md#the-two-fluids) |
| `kj.rheology.PipeFlow` | either one in a pipe, at a flow rate or at a pressure drop: `.pressure_drop`, `.Q`, `.Re`, `.f`, `.regime`, `.velocity()`, `.plug_radius`, `.plot()` | [Flow in a pipe](../rheology.md#flow-in-a-pipe) |

```{eval-rst}
.. autoclass:: kilojoule.rheology.PowerLaw
   :members: stress, apparent_viscosity

.. autoclass:: kilojoule.rheology.Bingham
   :members: stress, apparent_viscosity

.. autoclass:: kilojoule.rheology.PipeFlow
   :members: solve, Q, V, pressure_drop, head_loss, wall_shear_stress, wall_shear_rate, Re, f, regime, plug_radius, plug_velocity, hedstrom_number, critical_reynolds, formulas, velocity, plot, steps, table
```

## The velocity near a wall

[The velocity near a wall](../wall.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.wall.Wall` | a smooth wall in a turbulent flow, by its shear stress: `.u_tau`, `.y_plus()`, `.y()`, `.u()`, `.layer()`, `.plot()`; `Wall.of_plate()`, `Wall.of_pipe()` | [A wall](../wall.md#a-wall) |
| `kj.wall.PipeProfile` | the velocity across a pipe in turbulent flow, by the law of the wall and by the power law: `.u()`, `.U_max`, `.f`, `.plot()` | [Across a pipe](../wall.md#across-a-pipe) |

```{eval-rst}
.. autoclass:: kilojoule.wall.Wall
   :members: of_plate, of_pipe, tau_w, u_tau, viscous_length, sublayer_thickness, formulas, y_plus, y, u_plus, u, layer, plot, steps, table

.. autoclass:: kilojoule.wall.PipeProfile
   :members: Re, u_tau, f, U_max, U_max_power, formulas, u, plot, table
```

## Dimensional analysis

[Dimensional analysis](../dimensional.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.dimensional.pi_groups` | the dimensionless groups of a problem's variables, by the Buckingham Pi theorem | [The groups](../dimensional.md#the-groups) |
| `kj.dimensional.Groups` | the groups found: `.count`, `.rank`, `.matrix`, `.repeating`, `.steps()`, `.table()` | [The groups](../dimensional.md#the-groups) |
| `kj.dimensional.Group` | one group: `.expression`, `.latex`, `.powers`, `.name`, `.value()`, `.solve()` | [A model and its prototype](../dimensional.md#a-model-and-its-prototype) |

```{eval-rst}
.. autofunction:: kilojoule.dimensional.pi_groups

.. autoclass:: kilojoule.dimensional.Groups
   :members: count, dimensions, matrix, formulas, table, steps

.. autoclass:: kilojoule.dimensional.Group
   :members: expression, latex, name, value, solve
```
