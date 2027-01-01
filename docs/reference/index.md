---
title: Reference
updated: 2026-12-27
---

# Reference

The guides explain how to use kiloJoule. These pages list what there is to call: each function and class a notebook uses, with its arguments, grouped by what it's for.

A notebook reaches everything through two lines:

```python
import kilojoule as kj
from kilojoule.symbols import *
```

- **`kj.` has kiloJoule's tools:** `kj.setup`, `kj.states`, `kj.realfluid`, `kj.formulas`, `kj.solve`. `kj` is short for `kilojoule`, so these pages write a name in full: `kilojoule.setup` is `kj.setup`.
- **`from kilojoule.symbols import *` brings the names written inside calculations** into the notebook, so they need no `kj.` in front: `Quantity`, `Unknown`, the math functions, and the columns of the states and processes tables. Each is on `kj` too.

| Page | What's on it |
| --- | --- |
| [Setup and settings](notebook.md) | `kj.setup`, `kj.params`, property shortcuts, conventions, styles, settings files |
| [Calculations and display](calculations.md) | the `%%kilojoule` cell, `kj.Equation`, `kj.Text`, `kj.Summary`, `kj.cancel` |
| [Quantities, units and math](quantities.md) | `Quantity`, `kj.ureg`, `kj.constants`, the math and special functions |
| [States and processes](tables.md) | `kj.states`, `kj.processes`, and their columns |
| [Properties of substances](properties.md) | `kj.realfluid`, `kj.idealgas`, `kj.humidair`, `kj.solid`, `kj.diffusion`, property diagrams |
| [Mixtures, reactions and equilibrium](reactions.md) | `kj.Mixture`, `kj.reactions`, `kj.equilibrium` |
| [Solving and optimizing](solving.md) | `Unknown`, `kj.solve`, derivatives and integrals, `kj.Design`, `kj.minimize` and the rest |
| [Matrices, index notation and vector calculus](matrices.md) | `kj.matrix`, `kj.vector`, `kj.Index`, `kj.grad`, `kj.div`, `kj.curl` |
| [Formulas and sources](formulas.md) | `kj.formulas`, `kj.Formula`, `kj.Sources`, references |
| [Conduction, radiation and heat exchangers](models.md) | `kj.conduction.Grid`, `kj.radiation.Enclosure`, view factors, `kj.exchangers.HeatExchanger`, `kj.devices.Compressor` |
| [Flow fields, compressible flow, pipes and channels](fluids.md) | `kj.flow.Field`, `kj.flow.source`, `kj.flow.Cylinder`, `kj.flow.Panels`, `kj.compressible.Nozzle`, `kj.compressible.ObliqueShock`, `kj.pipes.System`, `kj.pipes.Pump`, `kj.pipes.Network`, `kj.channels.Channel`, `kj.rheology.PipeFlow`, `kj.wall.Wall`, `kj.dimensional.pi_groups` |
| [Stress, sections, beams and columns](solids.md) | `kj.stress`, `kj.sections`, `kj.beams`, `kj.columns`: `kj.stress.State`, `kj.sections.tee`, `kj.beams.Beam`, `kj.columns.Column` |
| [Particles in motion](dynamics.md) | `kj.dynamics.Motion`, `kj.dynamics.Path`, `kj.dynamics.Curve`, `kj.dynamics.Projectile` |
| [Figures, parts and snippets](figures.md) | `kj.figures`, `kj.gallery`, `kj.snippets` |
| [Exporting, homework and teaching](teaching.md) | `export_html`, `export_pdf`, answer checks, and the tools a course is built with |

Not on these pages:

- **Commands for a terminal,** such as `kilojoule course update`: see [The `kilojoule` command](../command-line.md).
- **Each formula:** see [Formula sets](../formulas/index.md).
- **Every setting:** see [Setting up a notebook](../setup.md#settings).
- **kiloJoule's internals.** A name that isn't here may change without notice.

```{toctree}
:maxdepth: 1
:hidden:

Setup and settings <notebook>
Calculations and display <calculations>
Quantities, units and math <quantities>
States and processes <tables>
Properties of substances <properties>
Mixtures, reactions and equilibrium <reactions>
Solving and optimizing <solving>
Matrices, index notation and vector calculus <matrices>
Formulas and sources <formulas>
Conduction, radiation and heat exchangers <models>
Flow fields, compressible flow, pipes and channels <fluids>
Stress, sections, beams and columns <solids>
Particles in motion <dynamics>
Figures, parts and snippets <figures>
Exporting, homework and teaching <teaching>
```
