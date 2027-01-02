---
title: Steady-flow devices
summary: Turbines, compressors, pumps, fans, nozzles, diffusers and valves, the machines and passages that a fluid flows through steadily. Each is treated as a control volume with the same energy balance, made simpler by what the device does.
group: Thermodynamics
terms: [steady-flow device, steady-flow energy balance, steady-flow energy equation, throttling, mixing chamber]
applies_to: [device=turbine, device=compressor, device=pump, device=fan, device=valve, device=nozzle, device=diffuser, thermo.device=heat exchanger]
formulas: [thermo.steady_flow_energy, thermo.throttling_valve, thermo.nozzle_exit_velocity]
builds_on: [system-and-control-volume, enthalpy, conservation-of-energy, mass-flow-rate]
---

# Steady-flow devices

## One balance for all of them

Each of these devices is a [control volume](system-and-control-volume.md) at [steady state](steady-state.md): the mass that flows in flows out, and nothing inside changes with time. With one inlet, $i$, and one exit, $e$, the energy balance for each unit of mass that passes through is

$$
q - w = h_e - h_i + \frac{\mathrm{Vel}_e^2 - \mathrm{Vel}_i^2}{2} + g (z_e - z_i)
$$

$q$ is the heat added, $w$ the shaft work the fluid does, $h$ the [enthalpy](enthalpy.md), $\mathrm{Vel}$ the velocity and $z$ the height. Multiplied by the mass flow rate $\dot{m}$ it gives rates, in kW: [First law, steady flow](../thermo/steady_flow_energy.toml). The devices differ only in which terms matter.

![An adiabatic turbine, with the enthalpy and pressure of the fluid at its inlet and exit and the work it delivers](../thermo/figures/adiabatic_turbine.svg)

## What each device does

Fluid passes through most of them too quickly to exchange much heat, so they are taken as adiabatic, and the change in height is negligible.

| Device | What it does | The balance becomes |
|---|---|---|
| Turbine | takes work from a fluid as its pressure falls | $w_{out} = h_i - h_e$ |
| Compressor | raises the pressure of a gas, with work | $w_{in} = h_e - h_i$ |
| Pump | raises the pressure of a liquid, with work | $w_{in} = h_e - h_i$, at best $v (p_e - p_i)$ |
| Fan | moves a gas with a small rise in pressure | as a compressor's |
| Nozzle | speeds a fluid up as its pressure falls | $\mathrm{Vel}_ e^2 / 2 = \mathrm{Vel}_ i^2 / 2 + h_i - h_e$ |
| Diffuser | slows a fluid down to raise its pressure | the same as a nozzle's |
| Valve | drops the pressure through a restriction, with no work | $h_e = h_i$ |

A valve's process is called throttling: see [Throttling valve](../thermo/throttling_valve.toml). The velocity terms matter only in nozzles and diffusers ([Exit velocity of a nozzle](../thermo/nozzle_exit_velocity.toml)), because 1 kJ/kg is the kinetic energy of a stream at about 45 m/s. A mixing chamber and a heat exchanger have more than one stream and no work, so the enthalpy that flows in flows out ([Adiabatic mixing of two streams](../thermo/adiabatic_mixing.toml)).

## What the balance can't tell you

The energy balance relates the inlet to the exit, and it can't say where the exit state will be. A real turbine delivers less work than a frictionless one, and a real compressor takes more. The second fact comes from the device's [isentropic efficiency](isentropic-efficiency.md), which compares it with an ideal device between the same pressures. kiloJoule's device objects put the two together: [Compressors, turbines, pumps and other devices](../../../docs/devices.md).
