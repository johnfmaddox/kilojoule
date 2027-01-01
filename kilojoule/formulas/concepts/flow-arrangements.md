---
title: Flow arrangements
summary: The directions in which a heat exchanger's two fluids pass each other. They flow the same way in parallel flow, opposite ways in counterflow, at right angles in cross flow, and in a mixture of these in a shell-and-tube exchanger. For the same size, counterflow transfers the most heat.
group: Heat exchangers
terms: [flow arrangement, counterflow, parallel-flow heat exchanger, cross-flow heat exchanger, shell-and-tube, shell pass, tube pass]
applies_to: [arrangement=parallel flow, arrangement=counterflow, arrangement=shell and tube, arrangement=cross flow]
builds_on: [conservation-of-energy, heat-rate-and-heat-flux]
---

# Flow arrangements

## Four arrangements

A heat exchanger passes heat from a hot fluid to a cold one through a wall. How the two streams are led past each other is its flow arrangement.

![Parallel flow, counterflow, cross flow, and a shell with one shell pass and two tube passes](../heat_transfer/figures/heat_exchangers.svg)

| Arrangement | The two fluids | Seen in |
|---|---|---|
| Parallel flow | enter at the same end and flow the same way | a tube inside a tube |
| Counterflow | enter at opposite ends and flow opposite ways | a tube inside a tube, plate exchangers |
| Cross flow | flow at right angles | car radiators, air coils |
| Shell and tube | one in a bundle of tubes, the other in the shell around them | process plant, condensers |

## Why it matters

In parallel flow the hottest hot fluid meets the coldest cold fluid. The temperature difference is large at the inlet and dies away, and the two streams approach one common temperature. The cold fluid can never leave hotter than the hot fluid leaves.

In counterflow the cold fluid leaves where the hot fluid enters. The difference stays more even along the length, and the cold fluid's outlet can be hotter than the hot fluid's outlet. For the same size and the same streams, counterflow transfers the most heat and parallel flow the least, with the others between. Parallel flow has its uses even so, where the wall must not get too hot or too cold at either end.

When one fluid boils or condenses, it stays at one temperature and the arrangement makes no difference.

## Mixed and unmixed, shells and passes

In cross flow it matters whether a stream can mix sideways as it goes. A fluid inside tubes, or between fins, is kept in separate passages and is unmixed. A fluid that flows freely over bare tubes is mixed. Each combination has its own relation.

A shell-and-tube exchanger is described by its passes. A tube pass is one trip of the tube fluid along the shell, and a shell pass is one trip of the shell fluid. With one shell pass and two tube passes, as drawn, the tube fluid runs counter to the shell fluid on one pass and parallel to it on the other, so the exchanger does less well than counterflow and better than parallel flow.

## In the formulas

Every relation for the [effectiveness](effectiveness-ntu.md) of a heat exchanger is for one arrangement, and so is every correction factor for the [log mean temperature difference](log-mean-temperature-difference.md). A formula's `arrangement` says which, and the [Heat exchangers](../heat_transfer/theory/heat-exchangers.md) page has a table for choosing.
