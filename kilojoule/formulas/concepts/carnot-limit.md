---
title: The Carnot limit
summary: The highest efficiency any heat engine can have between a hot and a cold reservoir, and the matching limits for refrigerators and heat pumps. It depends only on the two absolute temperatures, and only a reversible device reaches it.
group: Thermodynamics
terms: [Carnot efficiency, Carnot cycle, Carnot limit, Carnot engine, Carnot heat engine, Carnot refrigerator, Carnot heat pump, Carnot coefficient of performance, Carnot COP, Carnot principles, thermal reservoir, hot reservoir, cold reservoir]
formulas: [thermo.carnot_efficiency, thermo.carnot_cop_refrigerator, thermo.carnot_cop_heat_pump]
builds_on: [second-law, thermal-efficiency-and-cop, reversible-and-isentropic-processes]
---

# The Carnot limit

## Two reservoirs

A thermal reservoir is a body so large that it gives up or takes in heat without its temperature changing: the atmosphere, a lake, a furnace held at its temperature. A [heat engine](thermal-efficiency-and-cop.md) works between a hot reservoir at $T_H$ and a cold reservoir at $T_L$, and a refrigerator or a heat pump moves heat from the cold one to the hot one.

![A heat engine and a refrigerator or heat pump between two reservoirs](../thermo/figures/heat_engine_and_refrigerator.svg)

The [second law](second-law.md) has two consequences for them, the Carnot principles. No engine between two reservoirs is more efficient than a [reversible](reversible-and-isentropic-processes.md) one. And all reversible engines between the same two reservoirs have the same efficiency. So the best efficiency can't depend on the engine or on its working fluid. It depends on the two temperatures alone.

## The limits

| Device | The best it can do | Formula |
|---|---|---|
| Heat engine | $\eta_{Carnot} = 1 - \frac{T_L}{T_H}$ | [Carnot efficiency](../thermo/carnot_efficiency.toml) |
| Refrigerator | $\mathrm{COP}_ {R,Carnot} = \frac{T_L}{T_H - T_L}$ | [Carnot COP, refrigerator](../thermo/carnot_cop_refrigerator.toml) |
| Heat pump | $\mathrm{COP}_ {HP,Carnot} = \frac{T_H}{T_H - T_L}$ | [Carnot COP, heat pump](../thermo/carnot_cop_heat_pump.toml) |

The temperatures are absolute, in kelvins. An engine between 900 K and 300 K can turn at most two thirds of its heat into work. Its limit rises as the source gets hotter or the sink colder, which is why engines are run as hot as their materials allow. For a refrigerator or a heat pump the limit grows as the two temperatures come together: moving heat up a small temperature difference takes little work.

## The Carnot cycle

The Carnot cycle is a reversible cycle that reaches the limit. It takes in all its heat at $T_H$ and rejects all its heat at $T_L$, in two isothermal, constant-temperature, processes, and it goes between the two temperatures by two [isentropic](reversible-and-isentropic-processes.md) ones. Run backward, it is the ideal refrigerator. No practical machine follows it, because heat transfer with no temperature difference would take forever, but every real cycle is judged against it.

![The Carnot cycle on temperature and entropy axes: a rectangle whose area is the net work, over the heat rejected](figures/carnot_cycle.svg)

## Using it

The limit is a ceiling, not an estimate. Real engines fall well short of it, because their heat transfer and their machines are irreversible. Use it to rule out a claim that beats it, and to see how much could still be gained: the ratio of an engine's efficiency to its Carnot limit is its [second-law efficiency](exergy.md). The common mistake is to put in temperatures in °C.
