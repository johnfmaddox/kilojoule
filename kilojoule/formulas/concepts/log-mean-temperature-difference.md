---
title: Log mean temperature difference
summary: The average temperature difference between the two fluids of a heat exchanger for which the rate equation q = U A ΔT is exact. It is a logarithmic mean of the differences at the exchanger's two ends.
group: Heat exchangers
symbol: Delta_T_lm
terms: [log mean temperature difference, LMTD, mean temperature difference]
formulas: [heat_transfer.log_mean_temperature_difference, heat_transfer.lmtd_rate_equation, heat_transfer.lmtd_correction_factor]
builds_on: [overall-heat-transfer-coefficient, flow-arrangements, conservation-of-energy]
---

# Log mean temperature difference

## Why an average is needed

In a heat exchanger the hot fluid cools and the cold fluid warms as they go, so the temperature difference between them changes from one end to the other. The local heat flux is $U$ times the local difference, with $U$ the [overall heat transfer coefficient](overall-heat-transfer-coefficient.md). For the whole exchanger, the rate equation $q = U A \Delta T_{lm}$ needs the right average. Because the difference changes exponentially along the surface, that average is a logarithmic mean of its values at the two ends:

$$
\Delta T_{lm} = \frac{\Delta T_2 - \Delta T_1}{\ln(\Delta T_2/\Delta T_1)}
$$

![The two fluids' temperatures along a parallel-flow and a counterflow heat exchanger, with the temperature difference at each end](../heat_transfer/figures/exchanger_temperatures.svg)

## The two ends

Which temperatures meet at each end depends on the [flow arrangement](flow-arrangements.md):

| Arrangement | $\Delta T_1$ | $\Delta T_2$ |
|---|---|---|
| Parallel flow | $T_{h,i} - T_{c,i}$ | $T_{h,o} - T_{c,o}$ |
| Counterflow | $T_{h,i} - T_{c,o}$ | $T_{h,o} - T_{c,i}$ |

The log mean is less than the plain average of the two: 4 percent less when one difference is twice the other, 9 percent when it's three times. When the two are equal, the formula reads 0/0 and the mean is that difference. For the same four temperatures, counterflow has the larger log mean, so it needs less area.

## Other arrangements

For a shell-and-tube or cross-flow exchanger, work out the log mean as if it were counterflow and multiply by a correction factor $F$, which is 1 or less ([LMTD correction factor](../heat_transfer/lmtd_correction_factor.toml)). $F$ is 1 when one fluid stays at one temperature, as in a condenser. A design with $F$ below about 0.75 is sensitive to small changes and is best avoided.

## When to use it

The log mean needs all four inlet and outlet temperatures, so it suits sizing: the temperatures are given, and the area is wanted. When the outlets are the unknowns it takes trial and error, and the [effectiveness and NTU](effectiveness-ntu.md) do the same job directly. Both take $U$ and the specific heats as constant and the exchanger as losing no heat to its surroundings.

The same mean appears wherever one stream exchanges heat with something at a fixed temperature, as for flow in a tube whose wall is at one temperature ([Log mean temperature difference, uniform surface temperature](../heat_transfer/surface_log_mean_temperature_difference.toml)).
