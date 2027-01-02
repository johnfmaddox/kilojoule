---
title: Head and head loss
summary: Head is a fluid's mechanical energy for each unit of its weight, which is a height, in metres. Head loss is the head that friction in pipes and fittings takes from a flow, and pump head is the head a pump adds to it.
group: Fluid flow
symbol: h_L
terms: [head loss, head lost, pump head, head supplied by the pump, velocity head, pressure head, elevation head, total head, minor loss, major loss, "fittings' loss coefficient", loss coefficient of the fitting]
formulas: [fluids.head_loss, fluids.minor_loss, fluids.mechanical_energy_balance]
builds_on: [bernoulli-equation, conservation-of-energy, hydrostatic-pressure, friction-factor]
---

# Head and head loss

## Energy as a height

A flowing fluid carries mechanical energy in its pressure, in its motion and in its height. Divide each by the fluid's weight and it becomes a length, called a head. These are the terms of [Bernoulli's equation](bernoulli-equation.md), each divided by $\rho g$:

$$
H = \frac{p}{\rho g} + \frac{V^2}{2 g} + z
$$

The three are the pressure head, the velocity head and the elevation head, and their sum $H$ is the total head: the energy of each newton of fluid, in joules per newton, which is metres. It's the height to which that energy could lift the fluid. A pressure difference and a head are the same thing in different units, $\Delta p = \rho g h$, as for [hydrostatic pressure](hydrostatic-pressure.md): 10 m of water is 98 kPa, about one atmosphere.

Drawn along a pipe, the total head is the energy grade line, and the pressure and elevation heads together are the hydraulic grade line, the level to which the fluid would rise in a tube tapped into the pipe:

![The energy grade line falls along a pipe by the head lost, and the hydraulic grade line is a velocity head below it](../fluids/figures/grade_lines.svg)

## Head loss

With no friction, and no pump or turbine, the total head is the same all along a flow. In a real pipe, friction turns mechanical energy into internal energy, which warms the fluid a little, and the total head falls along the flow. The fall is the [head loss](../fluids/head_loss.toml):

$$
h_L = \left(f \frac{L}{D} + \Sigma K_L\right) \frac{V^2}{2 g}
$$

The first term is the friction along a length $L$ of pipe of diameter $D$, with the [friction factor](friction-factor.md) $f$, and is called the major loss. The second is the sum of the minor losses of the fittings. Both are counted in velocity heads of the mean velocity $V$.

## Minor losses

A valve, a bend, an entrance or a change of size stirs the flow up and loses $K_L$ velocity heads, where $K_L$ is the fitting's [loss coefficient](../fluids/minor_loss.toml), found by experiment:

| Fitting | $K_L$ |
|---|---|
| Entrance from a tank, sharp-edged | 0.5 |
| Entrance from a tank, well rounded | 0.03 |
| Exit into a tank | 1 |
| 90° elbow, threaded | 0.9 |
| 90° elbow, flanged | 0.3 |
| Gate valve, fully open | 0.2 |
| Globe valve, fully open | 10 |

Minor is only a name. In a short line with many fittings, the fittings can lose more head than the pipe does.

## Pump head

A pump adds head to a flow and a turbine takes head out. Between two points of a steady flow, the [mechanical energy balance](../fluids/mechanical_energy_balance.toml) is

$$
H_1 + h_{pump} = H_2 + h_{turbine} + h_L
$$

The pump head $h_{pump}$ is the energy the pump gives each newton of fluid. It isn't the height the fluid is raised: it pays for the rise in pressure, speed and height together, and for the losses. The power the fluid receives is its weight flow rate times the head, $\rho g \dot{V} h_{pump}$.
