---
title: Properties of substances
updated: 2026-12-27
---

# Properties of substances

The property modules. Each opens a substance by name and gives its properties by the same names: `water.specific_enthalpy(temperature=T_1, pressure=p_1)`. The properties themselves, with their full and short names, are listed in [Property names](../property-names.md).

| Module | For | Guide |
| --- | --- | --- |
| `kj.realfluid` | fluids as liquid, vapor or a mixture of the two | [Substances](../substances.md) |
| `kj.idealgas` | gases as ideal gases | [Substances](../substances.md) |
| `kj.humidair` | humid air | [Humid air](../humid-air.md) |
| `kj.solid` | solids, and real surfaces | [Heat-transfer properties](../heat-transfer-properties.md#solids) |
| `kj.diffusion` | diffusion coefficients of pairs of gases | [Heat-transfer properties](../heat-transfer-properties.md#diffusion-coefficients-of-gases) |

## Real fluids

| Name | What it does |
| --- | --- |
| `kj.realfluid.Properties("water")` | opens a fluid |
| `kj.realfluid.fluids()` | the fluids there are |
| `kj.realfluid.liquids()` | the liquids kiloJoule computes itself, such as glycols and oils |

```{eval-rst}
.. autoclass:: kilojoule.realfluid.Properties
   :members: source, references, correlations, convention, property_diagram

.. autofunction:: kilojoule.realfluid.fluids

.. autofunction:: kilojoule.realfluid.liquids
```

## Ideal gases

| Name | What it does |
| --- | --- |
| `kj.idealgas.Properties("air")` | opens a gas |

```{eval-rst}
.. autoclass:: kilojoule.idealgas.Properties
   :members: source, references, convention, ho_f_molar, go_f_molar, so_molar, HHV, LHV, property_diagram
```

## Humid air

| Name | What it does |
| --- | --- |
| `kj.humidair.Properties()` | humid air at a pressure |
| `.psychrometric_chart()` | draws the chart |

```{eval-rst}
.. autoclass:: kilojoule.humidair.Properties
   :members: pressure, convention, psychrometric_chart, property_diagram
```

## Solids and surfaces

| Name | What it does |
| --- | --- |
| `kj.solid.Properties("copper")` | opens a material: conductivity, specific heat, density |
| `kj.solid.Surface("black paint, Parsons")` | opens a real surface: emissivity and solar absorptivity |
| `kj.solid.materials()` | the materials there are |
| `kj.solid.surfaces()` | the surfaces there are |

```{eval-rst}
.. autoclass:: kilojoule.solid.Properties
   :members: source, references, correlations, thermal_conductivity, isobaric_specific_heat, density, thermal_diffusivity, total_hemispherical_emissivity

.. autoclass:: kilojoule.solid.Surface
   :members: source, references, correlations, total_normal_emissivity, solar_absorptivity

.. autofunction:: kilojoule.solid.materials

.. autofunction:: kilojoule.solid.surfaces
```

## Diffusion

| Name | What it does |
| --- | --- |
| `kj.diffusion.Properties("water", "air")` | opens a pair of gases |
| `kj.diffusion.pairs()` | the pairs there are |

```{eval-rst}
.. autoclass:: kilojoule.diffusion.Properties
   :members: mass_diffusivity, T_min, T_max, source, references, correlations

.. autofunction:: kilojoule.diffusion.pairs
```

## Property diagrams

A fluid's `property_diagram()`, or a short form such as `Ts_diagram()`, makes a `PropertyPlot`. States, processes and lines of constant property go on it. See [Property diagrams](../property-diagrams.md).

| Name | What it does |
| --- | --- |
| `Ts_diagram()`, `pv_diagram()`, `Tv_diagram()`, `hs_diagram()`, `ph_diagram()`, `pT_diagram()` | the usual diagrams of a fluid |
| `property_diagram(x="s", y="h")` | a diagram of any two properties |
| `.plot_state()`, `.plot_states()` | marks one state, or every state of the table |
| `.plot_process()` | draws the path between two states |
| `.plot_isobar()`, `.plot_isotherm()` and the rest | lines of constant property |
| `.show()` | shows the diagram, with a caption |

```{eval-rst}
.. autoclass:: kilojoule.plotting.PropertyPlot
   :members: plot_state, plot_states, plot_process, plot_isentropic_efficiency, plot_saturation_lines, plot_iso_line, plot_isobar, plot_isotherm, plot_isochor, plot_isenthalp, plot_isentrop, plot_critical_point, plot_triple_point, plot_point, plot, text, annotate, label_line, add_arrow, show
```

## The substance registry

Every module finds a substance through one list, by name, formula or identifier. See [Substances](../substances.md).

| Name | What it does |
| --- | --- |
| `kilojoule.substances.get()` | the substance a name or formula stands for |
| `kilojoule.substances.search()` | the substances that match some words |

```{eval-rst}
.. autofunction:: kilojoule.substances.get

.. autofunction:: kilojoule.substances.search

.. autoclass:: kilojoule.substances.Substance
```

## Warnings

```{eval-rst}
.. autoexception:: kilojoule.common.OutOfRangeWarning

.. autoexception:: kilojoule.common.KilojouleDeprecationWarning
```
