---
title: Choosing a tool
---

# Choosing a tool

A formula is one equation. Many engineering questions need more than one: the flow through a line of pipes depends on a friction factor that depends on the flow, and a heat exchanger's outlet temperatures depend on each other. A *tool* is a model of a whole device or system. You describe it, say what is known, and it sets up the equations, solves them and gives every result with its units, showing the formulas it used and where they come from.

This page says which tool answers which question. Each tool has a guide with worked examples, and each rests on theory that [Formulas and theory](formulas/index.md) introduces from the beginning.

## Start from the question

| The question | The tool | Its guide | The theory behind it |
| --- | --- | --- | --- |
| Which formula applies here, over what range, and from what source? | `kj.formulas` | [Formulas](formulas.md) | [Formulas and theory](formulas/index.md) |
| What comes out of a compressor, turbine, pump, nozzle or valve, and how much work does it take? | `kj.devices` | [Compressors, turbines, pumps and other devices](devices.md) | [Energy balances](formulas/thermo-energy-balances.md) |
| How big must a heat exchanger be, or what will one I have deliver? | `kj.exchangers` | [Heat exchangers](exchangers.md) | [Heat exchangers](formulas/heat_transfer-heat-exchangers.md) |
| What is the temperature inside a solid of any shape, steady or changing in time? | `kj.conduction` | [Conduction on a grid](conduction.md) | [Multidimensional conduction](formulas/heat_transfer-multidimensional-conduction.md) |
| How much heat do surfaces that face each other exchange by radiation? | `kj.radiation` | [Radiation in an enclosure](radiation.md) | [Radiation](formulas/heat_transfer-radiation.md) |
| What head does a pipe system take, and where does a pump run on it? | `kj.pipes` | [Pipe systems](pipes.md) | [Flow in pipes](formulas/fluids-pipe-flow.md) |
| How deep does water run in a channel, and where does it jump? | `kj.channels` | [Open channels](channels.md) | [Open-channel flow](formulas/fluids-open-channel.md) |
| What happens to a gas moving near or above the speed of sound? | `kj.compressible` | [Compressible flow](compressible.md) | [Compressible flow](formulas/fluids-compressible.md) |
| What does the flow around a body look like, and what lift does it give? | `kj.flow` | [Flow fields and potential flow](flow.md) | [Potential flow](formulas/fluids-potential-flow.md) |
| How does a liquid such as paint or slurry flow in a pipe? | `kj.rheology` | [Liquids that aren't Newtonian](rheology.md) | [Fluid basics](formulas/fluids-basics.md) |
| How does velocity vary close to a wall in turbulent flow? | `kj.wall` | [The velocity near a wall](wall.md) | [External flow](formulas/fluids-external-flow.md) |
| What are the largest stresses at a point, and how near is the material to yielding? | `kj.stress` | [Stress and strain at a point](stress.md) | [Stress transformation](formulas/solids-transformation.md) |
| What does a beam's or a shaft's cross section contribute to its strength and stiffness? | `kj.sections` | [Properties of sections](sections.md) | [Sections](formulas/solids-sections.md) |
| What are a beam's reactions, its shear force and bending moment, and how far does it deflect? | `kj.beams` | [Beams](beams.md) | [Bending](formulas/solids-bending.md), [Deflection](formulas/solids-deflection.md) |
| What load makes a column buckle, and how much may it carry? | `kj.columns` | [Columns](columns.md) | [Columns and buckling](formulas/solids-columns.md) |
| Where is a moving particle, how fast does it move, and when does it stop? | `kj.dynamics.Motion` | [Along a line](dynamics.md#along-a-line) | [Motion along a line](formulas/dynamics-line.md) |
| What is the acceleration on a curved path or a road? | `kj.dynamics.Path`, `kj.dynamics.Curve` | [Along a curved path](dynamics.md#along-a-curved-path) | [Motion along a curved path](formulas/dynamics-curved-paths.md) |
| How far does a thrown body go, or at what angle must it be thrown? | `kj.dynamics.Projectile` | [A projectile](dynamics.md#a-projectile) | [Projectiles](formulas/dynamics-projectiles.md) |

[Dimensional analysis](dimensional.md), which finds the dimensionless groups of any problem's variables, is with the mathematics, since it belongs to no one subject.

## What the tools have in common

- **Inputs carry units.** A tool takes quantities, in any units, and gives quantities back.
- **They show their work.** A tool's result comes with the equations behind it, in the form a `%%kilojoule` cell shows a calculation.
- **Every correlation is in the formula library.** A tool uses the same formulas you can call yourself, so each has its range, its source and a page that explains it.
- **Sources are cited.** What a tool used is in the notebook's list of sources ([Sources](sources.md)).

When no tool fits, the same problem can be written out as its own equations and solved: see [Solving equations](solver.md).
