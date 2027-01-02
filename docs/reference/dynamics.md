---
title: Particles in motion
updated: 2026-12-31
---

# Particles in motion

The tools for the motion of a particle. The relations they use are in the formula set [Dynamics](../formulas/dynamics.md), and [`kj.setup("dynamics")`](../setup.md#the-dynamics-preset) gives a notebook the names and tables for the subject.

## Along a line

[Particles in motion](../dynamics.md) is the guide.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.dynamics.Motion` | a particle on a line from its position, velocity or acceleration as a function of time, of position or of velocity: `.s`, `.v`, `.a`, `.at()`, `.stops()`, `.distance()`, `.plot()`, `.steps()`; `Motion.from_graph(t=, v=, s_0=)`, `Motion.from_data(t=, s=)` | [Along a line](../dynamics.md#along-a-line) |
| `kj.dynamics.MotionData` | the velocity and the acceleration from measured positions | [From measurements](../dynamics.md#from-measurements) |
| `kj.dynamics.State` | the particle at one time: its position, velocity and acceleration | [Along a line](../dynamics.md#along-a-line) |

```{eval-rst}
.. autoclass:: kilojoule.dynamics.Motion
   :members: from_graph, from_data, s, v, a, at, stops, displacement, distance, average_velocity, average_speed, formulas, plot, steps, table

.. autoclass:: kilojoule.dynamics.MotionData
   :members: t_mid, steps

.. autoclass:: kilojoule.dynamics.State
```

## Along a curved path

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.dynamics.Path` | a particle on a curved path from its position vector as a function of time: `.v`, `.a`, `.speed`, `.a_t`, `.a_n`, `.rho`, `.v_r`, `.v_theta`, `.at()`, `.relative_to()`, `.plot()`, `.steps()`; `Path.polar(r=, theta=, time=)` | [Along a curved path](../dynamics.md#along-a-curved-path) |
| `kj.dynamics.PathPoint` | the particle at one time, with every part of its velocity and acceleration | [Along a curved path](../dynamics.md#along-a-curved-path) |
| `kj.dynamics.Curve` | a path given by its shape, y(x): `.slope`, `.at(x, speed=, a_t=)`, `.plot()` | [A road of known shape](../dynamics.md#a-road-of-known-shape) |
| `kj.dynamics.CurvePoint` | a particle at a place on it: its velocity, acceleration and the radius of curvature | [A road of known shape](../dynamics.md#a-road-of-known-shape) |

```{eval-rst}
.. autoclass:: kilojoule.dynamics.Path
   :members: polar, r, v, a, speed, a_t, a_n, rho, distance, theta, v_r, v_theta, a_r, a_theta, at, relative_to, formulas, plot, steps, table

.. autoclass:: kilojoule.dynamics.PathPoint

.. autoclass:: kilojoule.dynamics.Curve
   :members: slope, at, formulas, plot

.. autoclass:: kilojoule.dynamics.CurvePoint
   :members: steps
```

## Projectiles

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.dynamics.Projectile` | a particle in flight under gravity, from its launch speed and angle, or from one of them and where it lands or a point it passes: `.range`, `.time_of_flight`, `.peak_height`, `.impact_speed`, `.angles`, `.at()`, `.plot()`, `.steps()` | [A projectile](../dynamics.md#a-projectile) |
| `kj.dynamics.Instant` | a projectile at one instant: its position, velocity, speed and direction | [At an instant](../dynamics.md#at-an-instant) |

```{eval-rst}
.. autoclass:: kilojoule.dynamics.Projectile
   :members: v_0, angle, angles, y_0, g, time_of_flight, range, peak_height, peak, impact, impact_speed, impact_angle, at, formulas, plot, steps, table

.. autoclass:: kilojoule.dynamics.Instant
   :members: position, velocity
```
