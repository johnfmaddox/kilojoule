---
title: Isentropic efficiency
summary: How close an adiabatic turbine, compressor, pump or nozzle comes to the ideal, isentropic device that works between the same inlet state and the same exit pressure.
group: Thermodynamics
terms: [isentropic efficiency, isentropic efficiencies, isentropic turbine efficiency, isentropic compressor efficiency, isentropic pump efficiency, isentropic nozzle efficiency, isentropic diffuser efficiency]
formulas: [thermo.turbine_isentropic_efficiency, thermo.compressor_isentropic_efficiency, thermo.nozzle_isentropic_efficiency]
builds_on: [reversible-and-isentropic-processes, steady-flow-devices, enthalpy, entropy]
---

# Isentropic efficiency

## The ideal to compare with

A turbine, a compressor, a pump or a nozzle exchanges little heat with its surroundings, so it's treated as adiabatic. The best an adiabatic device can do is to generate no [entropy](entropy.md), and its process is then [isentropic](reversible-and-isentropic-processes.md): the fluid leaves with the entropy it came in with.

That defines an ideal exit state, marked with an $s$. It has the real device's exit pressure and the inlet's entropy. The real exit state is at the same pressure, at a higher entropy and a higher [enthalpy](enthalpy.md).

![Actual and isentropic paths between two pressures on enthalpy-entropy axes: an expansion and a compression](../thermo/figures/isentropic_efficiencies.svg)

## The definitions

The efficiency compares the real device with the isentropic one, with the smaller quantity on top, so it's never above 1.

| Device | Isentropic efficiency | Formula |
|---|---|---|
| Turbine | $\eta_t = \frac{h_i - h_e}{h_i - h_{e,s}}$, the actual work over the isentropic work | [turbine](../thermo/turbine_isentropic_efficiency.toml) |
| Compressor, pump | $\eta_c = \frac{h_{e,s} - h_i}{h_e - h_i}$, the isentropic work over the actual work | [compressor](../thermo/compressor_isentropic_efficiency.toml), [pump](../thermo/pump_isentropic_efficiency.toml) |
| Nozzle | $\eta_N = \frac{h_i - h_e}{h_i - h_{e,s}}$, the actual gain in kinetic energy over the isentropic gain | [nozzle](../thermo/nozzle_isentropic_efficiency.toml) |

$h_i$ and $h_e$ are the enthalpies at the inlet and at the actual exit, and $h_{e,s}$ the enthalpy at the isentropic exit. For a liquid in a pump, the isentropic work is close to $v (p_e - p_i)$, and no entropy need be looked up. A [diffuser](../thermo/diffuser_isentropic_efficiency.toml)'s efficiency has the compressor's form, with the kinetic energy the fluid gives up in place of the work.

## Using it

A problem usually gives the efficiency and asks for the real exit state. Find $h_i$ and $s_i$ at the inlet, then $h_{e,s}$ at the exit pressure and the entropy $s_i$. The definition gives $h_e$, and the exit pressure with $h_e$ fixes the real exit state. kiloJoule's [devices](../../../docs/devices.md) do these steps.

Well-designed compressors reach 80 to 90 percent, and large turbines and nozzles more than 90 percent. Small machines do worse.

## What it isn't

It rates one adiabatic device, not a cycle: a cycle's measure is its [thermal efficiency](thermal-efficiency-and-cop.md). It also isn't the second-law efficiency of [exergy](exergy.md) analysis, which compares the device with a reversible one between the same two end states. And it doesn't apply to a compressor that's cooled on purpose, which is compared with a reversible isothermal compression instead.
