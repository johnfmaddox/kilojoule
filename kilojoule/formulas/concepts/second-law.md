---
title: The second law of thermodynamics
summary: The law that gives processes a direction. Heat flows by itself only from hot to cold and no engine turns heat wholly into work, so every real process generates entropy.
group: Thermodynamics
terms: [second law of thermodynamics, second law, Kelvin–Planck statement, Kelvin-Planck statement, Clausius statement, increase of entropy principle]
applies_to: [law=second law]
builds_on: [conservation-of-energy, thermal-efficiency-and-cop, work-and-heat]
---

# The second law of thermodynamics

## Why a second law

The first law, [conservation of energy](conservation-of-energy.md), keeps count of energy. It would be satisfied just as well by a cold cup of coffee that warmed itself by cooling the room, or by a gas that gathered itself into one half of its tank. Those never happen. Real processes go one way, and the second law says which.

It also says that energy has quality as well as quantity. Work can be turned wholly into heat, as a brake does. Heat can only partly be turned into work, and the hotter its source, the larger the part.

## Two statements

The law is stated in terms of two devices that work in a cycle, the [heat engine and the refrigerator](thermal-efficiency-and-cop.md):

- **Kelvin–Planck statement:** no device that works in a cycle can deliver net work while it exchanges heat with a single thermal reservoir, a body that stays at one temperature. An engine must reject some of its heat to a colder body, so its thermal efficiency is below 100 percent.
- **Clausius statement:** no device that works in a cycle can move heat from a colder body to a hotter one with no other effect. A refrigerator needs work.

The two are equivalent: a device that broke one could be used to break the other.

## In numbers

Calculations use the law through [entropy](entropy.md). Every real process generates entropy, an ideal, [reversible](reversible-and-isentropic-processes.md) one generates none, and none destroys it: $S_{gen} \ge 0$. This is the increase of entropy principle. A formula marked `second law` rests on it, in one of three ways:

| Kind | What it gives | Example |
|---|---|---|
| A limit | the best any device could do between two temperatures | [Carnot efficiency](../thermo/carnot_efficiency.toml) |
| An entropy balance | whether a process is possible, and the entropy it generates | [Second law, closed system](../thermo/second_law_closed_system.toml) |
| An ideal to compare with | a real device's performance, set against a reversible one's | [Isentropic efficiency, turbine](../thermo/turbine_isentropic_efficiency.toml) |

The first kind is the [Carnot limit](carnot-limit.md), and the third the [isentropic efficiency](isentropic-efficiency.md).
