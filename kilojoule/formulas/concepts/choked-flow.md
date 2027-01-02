---
title: Choked flow
summary: A gas flow is choked when it has reached the speed of sound at the narrowest section of its passage. The mass flow rate is then the most the gas upstream can supply, and lowering the pressure downstream passes no more.
group: Fluid flow
terms: [choked flow, choked, choking, chokes, critical pressure ratio, back pressure, sonic throat, converging-diverging nozzle]
formulas: [fluids.choked_mass_flow, fluids.critical_pressure_ratio]
builds_on: [mach-number, stagnation-properties, mass-flow-rate]
---

# Choked flow

## A limit on the flow rate

Lower the pressure downstream of a nozzle and more gas flows through it, but only up to a point. As a gas expands from a given [stagnation state](stagnation-properties.md) it speeds up and thins out, and the mass flow through each unit of area, $\rho V$, is largest at [Mach 1](mach-number.md). When the narrowest section, the throat, reaches Mach 1, the nozzle passes all it can. It is choked.

The pressure of the surroundings a nozzle empties into is its back pressure. Lowering the back pressure of a choked nozzle changes nothing upstream of the sonic throat, because the news would have to travel upstream as a pressure wave, at the speed of sound, against gas moving just as fast.

![The mass flow rate through a converging nozzle as the back pressure is lowered: it rises until the throat is sonic, and then stays](figures/choked_nozzle_flow.svg)

## When it happens

A nozzle that only converges chokes when the back pressure falls to the critical pressure ratio times the upstream stagnation pressure $p_0$:

$$
\frac{p^*}{p_0} = \left( \frac{2}{\gamma + 1} \right)^{\gamma/(\gamma - 1)}
$$

$p^*$ is the pressure at the sonic throat and $\gamma$ the ratio of specific heats. The ratio is 0.528 for air, so a hole, a valve or a nozzle that lets air out to the atmosphere is choked whenever the absolute pressure behind it is above about 1.9 atmospheres.

## How much flows

With its throat sonic, a nozzle passes an ideal gas at the rate

$$
\dot{m} = A^* p_0 \sqrt{\frac{\gamma}{R T_0}} \left( \frac{2}{\gamma + 1} \right)^{(\gamma + 1)/(2 (\gamma - 1))}
$$

This choked [mass flow rate](mass-flow-rate.md) depends on the throat's area $A^*$, the gas constant $R$ and the stagnation pressure and temperature upstream, and on nothing downstream. That's how a sonic nozzle meters a gas, and how a relief valve is sized. Choked doesn't mean the flow rate can't rise: it's in proportion to $p_0$, so raising the pressure upstream still passes more.

## Past the throat

A converging-diverging nozzle has a widening part after its throat. Once it's choked, the gas there can slow down again, subsonic, or go on speeding up, supersonic, and the back pressure decides which. In between, the flow is supersonic as far as a [normal shock](shock-waves.md) that stands inside the nozzle.

![The pressure along a converging-diverging nozzle as the back pressure is lowered: subsonic, a shock in the nozzle, and supersonic to the exit](../fluids/figures/nozzle_regimes.svg)

Such a nozzle chokes at a higher back pressure than a converging one, since its diverging part recovers pressure from the subsonic flow. A throat isn't the only cause, either. Friction in a long duct, and heating, both drive a flow toward Mach 1, and a duct whose flow reaches it at the outlet is choked in the same sense.
