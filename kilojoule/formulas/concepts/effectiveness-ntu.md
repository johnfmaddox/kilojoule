---
title: Effectiveness and NTU
summary: A way to find what a heat exchanger does without knowing its outlet temperatures. The effectiveness is its heat rate over the largest possible, and for one flow arrangement it depends only on the number of transfer units, NTU = UA/C_min, and the ratio of the two streams' heat capacity rates.
group: Heat exchangers
symbol: epsilon
terms: [heat exchanger effectiveness, effectiveness-NTU, number of transfer units, NTU, heat capacity rate, temperature effectiveness]
formulas: [heat_transfer.heat_exchanger_effectiveness, heat_transfer.number_of_transfer_units, heat_transfer.heat_capacity_rate]
builds_on: [overall-heat-transfer-coefficient, flow-arrangements, conservation-of-energy, specific-heats]
---

# Effectiveness and NTU

## Heat capacity rates

A stream's heat capacity rate is its mass flow rate times its [specific heat](specific-heats.md), $C = \dot{m} c_p$, in W/K: the heat rate it takes to change the stream's temperature by one degree. An [energy balance](conservation-of-energy.md) on each stream of a heat exchanger gives

$$
q = C_h (T_{h,i} - T_{h,o}) = C_c (T_{c,o} - T_{c,i})
$$

so the stream with the smaller rate, $C_{\min}$, changes temperature more. A stream that boils or condenses doesn't change temperature at all, and its heat capacity rate is in effect infinite.

## Effectiveness

The most any exchanger could transfer is $q_{\max} = C_{\min} (T_{h,i} - T_{c,i})$: the stream that changes more goes through the whole difference between the two inlets. Only a counterflow exchanger with no end of area reaches it. The effectiveness is the fraction of it that a real exchanger transfers:

$$
\varepsilon = \frac{q}{q_{\max}}
$$

Once $\varepsilon$ is known, $q = \varepsilon C_{\min} (T_{h,i} - T_{c,i})$ needs only the inlet temperatures, and the energy balances give the outlets.

## Number of transfer units

The number of transfer units is the exchanger's size without dimensions, its overall conductance ([overall heat transfer coefficient](overall-heat-transfer-coefficient.md) times area) over the smaller heat capacity rate:

$$
\mathrm{NTU} = \frac{UA}{C_{\min}}
$$

For each [flow arrangement](flow-arrangements.md) the effectiveness depends on NTU and on the ratio $C_r = C_{\min}/C_{\max}$ alone. Some values:

| NTU | Any arrangement, $C_r = 0$ | Counterflow, $C_r = 1$ | Parallel flow, $C_r = 1$ |
|---|---|---|---|
| 0.5 | 0.39 | 0.33 | 0.32 |
| 1 | 0.63 | 0.50 | 0.43 |
| 3 | 0.95 | 0.75 | 0.50 |
| 5 | 0.99 | 0.83 | 0.50 |

At a small NTU the arrangement hardly matters. At a large one it decides the result, and area added beyond an NTU of about 3 buys less and less.

![The effectiveness of a counterflow and of a parallel-flow heat exchanger against NTU, a curve for each ratio of the heat capacity rates](figures/effectiveness_ntu_chart.svg)

## Using it

It suits rating: the exchanger and the inlet temperatures are given, and the heat rate and the outlets are wanted. Work out the two heat capacity rates, NTU and $C_r$, take $\varepsilon$ from the relation for the arrangement, and the rest follows with no trial and error. It also sizes an exchanger, with the relation solved for NTU. The [log mean temperature difference](log-mean-temperature-difference.md) rests on the same assumptions and gives the same answers.

Some relations, those for shell-and-tube exchangers above all, are written with a temperature effectiveness $P$ in place of $\varepsilon$: one fluid's own temperature change over the difference between the inlets ([Temperature effectiveness](../heat_transfer/temperature_effectiveness.toml)). It doesn't need to know which fluid has the smaller heat capacity rate, and for that fluid it equals $\varepsilon$.
