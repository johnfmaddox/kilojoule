---
title: Polytropic process
summary: A process in which pressure and specific volume follow p v^n = constant. The exponent n is 0 for constant pressure, 1 for an isothermal ideal gas, the ratio of specific heats for an isentropic one, and very large for constant volume.
group: Thermodynamics
symbol: n
terms: [polytropic process, polytropic, polytropic exponent]
formulas: [thermo.polytropic_boundary_work, thermo.steady_flow_compression_work]
builds_on: [work-and-heat, ideal-gas, state-and-properties]
---

# Polytropic process

## One family of paths

When a gas is compressed or expanded in a cylinder or a compressor, its pressure and specific volume usually fit

$$
p v^n = \mathrm{constant}
$$

for some fixed exponent $n$. Such a process is polytropic, and $n$ is the polytropic exponent. Between two states, $p_1 v_1^n = p_2 v_2^n$. The relation describes the path, and $n$ is fitted to it. It isn't a law: the value of $n$ depends on how much heat the gas exchanges along the way.

![Pressure against volume for isothermal, polytropic and isentropic compression between the same two pressures](../thermo/figures/compression_paths.svg)

## What the exponent means

Several familiar processes are members of the family:

| $n$ | Process |
|---|---|
| 0 | constant pressure |
| 1 | constant temperature (isothermal), for an [ideal gas](ideal-gas.md) |
| $\gamma$ | [isentropic](reversible-and-isentropic-processes.md): no heat transfer and no friction, for an ideal gas with constant specific heats |
| very large | constant volume |

$\gamma$ is the [ratio of specific heats](specific-heats.md), about 1.4 for air. A real compression loses some heat to the cylinder walls and falls between the isothermal and the isentropic, with $n$ between 1 and $\gamma$. The more the gas is cooled as it is compressed, the closer $n$ comes to 1 and the less work the compression takes.

## Work along the path

Because the path is a power law, the [boundary work](work-and-heat.md) has a closed form ([Boundary work, polytropic process](../thermo/polytropic_boundary_work.toml)):

$$
w_b = \frac{p_2 v_2 - p_1 v_1}{1 - n}
$$

This fails at $n = 1$, where the [isothermal form](../thermo/isothermal_boundary_work.toml), a logarithm, takes its place. In a compressor the gas flows through, and the work is the integral of $v \mathrm{d}p$ in place of $p \mathrm{d}v$, which comes to $n$ times as much: [Work of compressing an ideal gas in steady flow](../thermo/steady_flow_compression_work.toml).

## Temperatures along the path

For an ideal gas, putting $pv = RT$ into the path ties the temperature to the pressure or to the volume:

$$
\frac{T_2}{T_1} = \left(\frac{p_2}{p_1}\right)^{(n-1)/n} = \left(\frac{v_1}{v_2}\right)^{n-1}
$$

With $n = \gamma$ these are the [isentropic relations](../thermo/isentropic_temperature.toml). With $n = 1$ the temperature doesn't change, as it must.
