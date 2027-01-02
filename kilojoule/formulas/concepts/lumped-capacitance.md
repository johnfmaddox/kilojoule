---
title: Lumped capacitance
summary: The approximation that a solid being heated or cooled is at one temperature throughout, which changes only with time. It holds when the Biot number is below about 0.1, and it gives an exponential approach to the fluid's temperature.
group: Conduction
terms: [lumped capacitance, time constant, thermal time constant, lumped body, lumped solid, lumped system]
applies_to: [conduction=lumped]
formulas: [heat_transfer.lumped_capacitance_temperature, heat_transfer.lumped_time_constant]
builds_on: [biot-number, conservation-of-energy, convection-coefficient, thermal-resistance]
---

# Lumped capacitance

## One temperature for the whole body

A small copper ball taken hot from an oven into cool air has practically the same temperature at its center as at its surface while it cools. Conduction inside it is so much easier than convection from its surface that differences inside even out as fast as they form. The lumped capacitance method takes that as exact: the solid is one lump with one temperature $T(t)$.

An [energy balance](conservation-of-energy.md) on the lump says that its stored energy falls at the rate at which convection carries heat away, $\rho V c_p\thinspace dT/dt = -hA_s(T - T_\infty)$, with $h$ the [convection coefficient](convection-coefficient.md). For a solid that starts at $T_i$ in a fluid that stays at $T_\infty$, the solution is

$$
\frac{T - T_\infty}{T_i - T_\infty} = e^{-t/\tau_t} \qquad \tau_t = \frac{\rho V c_p}{h A_s}
$$

$V$ is the solid's volume, $A_s$ its surface area, $\rho$ its density and $c_p$ its specific heat.

## The time constant

The thermal time constant $\tau_t$ is the product of a [thermal resistance](thermal-resistance.md), $1/(hA_s)$ for convection, and a thermal capacitance, $\rho V c_p$, the energy the solid stores for each degree. It's the same as a capacitor that discharges through a resistor.

![The temperature difference between a lumped body and the fluid, falling exponentially with time to 36.8 percent of its first value after one time constant](../heat_transfer/figures/lumped_response.svg)

After one time constant the difference from the fluid's temperature is down to 36.8 percent of where it started, and after five it's under 1 percent. Small, light things with a lot of surface respond fast, which is why a thermocouple that must follow a changing temperature is made of fine wire.

## When it holds

When the [Biot number](biot-number.md) on $L_c = V/A_s$ is below about 0.1. The temperature differences inside the solid are then no more than about 5 percent of the difference between the solid and the fluid. At a larger Biot number the inside lags well behind the surface, and the temperature has to be found as a function of position too: see [Transient conduction](../heat_transfer/theory/transient-conduction.md).

A formula marked `lumped` is built on this approximation. The same balance can take other terms, and the library has it with [radiation from the surface](../heat_transfer/lumped_radiation_time.toml), with a [convection coefficient that changes with temperature](../heat_transfer/variable_h_lumped_temperature.toml), and with [heat generated in the solid or a heat flux on part of its surface](../heat_transfer/general_lumped_temperature.toml).
