---
title: Particles in motion
updated: 2026-12-31
---

# Particles in motion

The tools for the motion of a particle. The relations they use are in the formula set [Dynamics](../formulas/dynamics.md), and [`kj.setup("dynamics")`](../setup.md#the-dynamics-preset) gives a notebook the names and tables for the subject.

## Projectiles

[Particles in motion](../dynamics.md) is the guide.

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
