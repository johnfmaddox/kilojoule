---
title: Flow boiling regimes
summary: What happens along a heated tube as a liquid pumped through it boils, from the first bubbles at the wall through a thin film of liquid to drops in vapor. The heat transfer is excellent while the wall is wet and falls sharply where it dries.
group: Phase change
terms: [flow boiling, forced convection boiling, subcooled boiling, saturated flow boiling, flow boiling regimes, dryout, departure from nucleate boiling, mist flow]
applies_to: [phase=flow boiling]
formulas: [heat_transfer.onset_of_nucleate_boiling, heat_transfer.onset_of_nucleate_boiling_water, heat_transfer.chen_flow_boiling, heat_transfer.kandlikar_flow_boiling, heat_transfer.kim_mudawar_dryout_quality]
builds_on: [boiling-curve, nucleation-sites, two-phase-flow, saturation-and-quality, convection-coefficient]
---

# Flow boiling regimes

## Boiling on the move

Flow boiling is the boiling of a liquid as it's pumped through a heated channel, as in a boiler tube or an evaporator. In [pool boiling](boiling-curve.md) the liquid is at rest and one surface temperature goes with one regime. Here the fluid changes along the way. Liquid enters, its [quality](saturation-and-quality.md) $X$ rises as heat is added, and the regimes follow one another along the tube.

Two mechanisms carry the heat. Bubbles grow at [nucleation sites](nucleation-sites.md) on the wall, as in a pool, and the flow itself carries heat by convection. Bubbles matter most at a high heat flux and a low quality, and convection at a high quality and a high mass flux.

## Along a heated tube

This is a vertical tube with the same heat flux all along it. Liquid below its saturation temperature enters at the bottom.

![A vertical tube heated evenly along its length, which liquid enters at the bottom and vapor leaves at the top, with the wall's and the fluid's temperature and the heat transfer coefficient plotted beside it: liquid alone, subcooled boiling, saturated boiling in bubbly and then slug flow, annular flow whose film evaporates while the coefficient climbs, dryout where the coefficient falls and the wall's temperature jumps, drops in vapor, and vapor alone](figures/flow_boiling_regions.svg)

| Region | What the flow looks like | What carries the heat |
|---|---|---|
| Liquid | Liquid only | Convection to the liquid |
| Subcooled boiling | Bubbles at the wall, which condense again in the cooler liquid of the core | Bubbles and convection |
| Saturated boiling | Bubbly flow, then slug flow as the bubbles join | Mostly bubbles |
| Film evaporation | Annular flow: a film of liquid on the wall around a core of fast vapor | Convection through the film, which evaporates at its surface |
| Drops in vapor | Mist flow: the film is gone, and the vapor carries the last liquid as drops | Convection to the vapor, helped a little by the drops |
| Vapor | Vapor only | Convection to the vapor |

The quality is zero where the liquid's mean temperature reaches saturation. Boiling starts before that, in subcooled boiling, because the liquid at the wall is hotter than the mean. It starts where the heat flux and the wall's superheat reach the [onset of nucleate boiling](../heat_transfer/onset_of_nucleate_boiling.toml), for which water has [a correlation of its own](../heat_transfer/onset_of_nucleate_boiling_water.toml). Real tubes don't always go through every region: the sequence depends on the heat flux, the mass flux, the tube's diameter and the fluid.

## Why the coefficient climbs in annular flow

As liquid turns to vapor, the flow speeds up, because the vapor takes far more room. The fast core drags the film along, and the film gets thinner as it evaporates. Heat then has only a thin, well-stirred layer to cross, so the [coefficient](convection-coefficient.md) climbs all the way to dryout.

The same thin film cools the wall so well that little of the liquid on it is superheated enough to grow bubbles. Nucleation is suppressed. Correlations such as [Chen's](../heat_transfer/chen_flow_boiling.toml) say this with two factors: one above 1 that raises the convection, and one below 1 that reduces the nucleate boiling.

## Two ways the wall dries

All of this holds while the wall is wet. It can lose its liquid in two ways, and each is a [critical heat flux](boiling-curve.md) of a flow.

![Two lengths of a heated vertical tube where the heat transfer fails: departure from nucleate boiling, where the core is still liquid and bubbles crowd together at the wall until a patch of vapor covers it, and dryout, where the core is already vapor and the liquid film on the wall thins until it ends, leaving drops in the vapor above](figures/boiling_crises.svg)

| | Departure from nucleate boiling | Dryout |
|---|---|---|
| Where | Low quality, or still subcooled | High quality, in annular flow |
| Heat flux | High | Lower |
| What happens | Bubbles crowd at the wall and join into a layer of vapor, with plenty of liquid in the core | The film evaporates until none is left |
| The wall's temperature | Jumps quickly, often enough to damage the tube | Rises less and more slowly, since fast vapor still cools the wall |

The first is the danger in a pressurized-water reactor, whose water hardly boils. The second is the limit of a boiler or an evaporator tube, where most of the liquid is meant to evaporate. The [dryout quality](../heat_transfer/kim_mudawar_dryout_quality.toml) says where it begins in a small channel.

## After dryout

Beyond dryout the wall heats the vapor, and the vapor heats the drops. That second step is slow, so the two aren't at one temperature: the vapor can be well superheated while there are still drops in it at saturation. A quality worked out from an energy balance, which takes both to be at saturation, then says more vapor than there is. A correlation for a wet wall, such as Chen's, doesn't hold here.

## Level tubes

In a level tube gravity pulls the liquid to the bottom, and how much that matters depends on the speed.

![Four cross-sections of a level tube in which a liquid boils: at a low mass flux the liquid lies along the bottom with a flat surface; faster, its surface is wavy and wets more of the wall; faster still, the liquid is a film all around the wall, thicker at the bottom; and where that film dries out, the top of the tube is dry first](figures/horizontal_tube_boiling.svg)

At a low mass flux the flow is stratified, and the top of the tube stays mostly dry. Faster, waves climb the sides, and then the liquid covers the whole wall as an annular film. That film is thinnest at the top, so dryout starts there and works its way down the sides over some length of tube. Correlations for level tubes use the [Froude number](froude-number.md) to tell whether gravity wins.
