---
title: Stress, sections, beams and columns
updated: 2026-12-31
---

# Stress, sections, beams and columns

The tools of solid mechanics: the stress and the strain at a point, the properties of a section, and a beam on any supports under any loads. The relations they use are the formulas of the [solid mechanics set](../formulas/solids.md).

## Stress and strain at a point

[Stress and strain at a point](../stress.md) is the guide, and lists every result a state and a strain give. `kj.stress` loads on first use.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.stress.State` | the stress at a point, in a plane or in three dimensions: `.sigma_1`, `.theta_p`, `.tau_abs`, `.von_mises`, `.turned()`, `.safety_factor()`, `.strain()`, `.plot()` | [Principal stresses and Mohr's circle](../stress.md#principal-stresses-and-mohrs-circle) |
| `kj.stress.Strain` | the strain at a point of a surface, from three strains or a rosette's readings: `.epsilon_1`, `.theta_p`, `.gamma_max`, `.turned()`, `.stress()`, `.plot()` | [Strain and strain rosettes](../stress.md#strain-and-strain-rosettes) |
| `.steps()`, `.formulas`, `.table()` | a state's or a strain's steps, the library's formulas behind it, and its results as text | [Showing the steps](../stress.md#showing-the-steps) |

```{eval-rst}
.. autoclass:: kilojoule.stress.State
   :members: principal, directions, turned, safety_factor, strain, plot, steps, formulas, table

.. autoclass:: kilojoule.stress.Strain
   :members: from_rosette, turned, stress, plot, steps, formulas, table
```

## Sections

[Properties of sections](../sections.md) is the guide, and lists every result a section gives. `kj.sections` loads on first use.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.sections.rectangle`, `circle`, `tube`, `triangle`, `semicircle`, `polygon` | the simple shapes, each a section | [The shapes](../sections.md#the-shapes) |
| `kj.sections.I`, `channel`, `tee`, `angle`, `box` | the rolled and built-up shapes | [The shapes](../sections.md#the-shapes) |
| `kj.sections.Section` | a section: `.A`, `.centroid`, `.I_x`, `.I_y`, `.S_x`, `.Z_x`, `.r_x`, `.Q()`, `.width_at()`, `.at()`, `+` and `-`, `.plot()`, `.steps()` | [What a section gives](../sections.md#what-a-section-gives) |

```{eval-rst}
.. autoclass:: kilojoule.sections.Section
   :members: centroid, c, S_x, S_top, S_bottom, S_y, shape_factor, r_x, r_y, r_min, Q, width_at, about, at, plot, steps, formulas, table

.. autofunction:: kilojoule.sections.rectangle

.. autofunction:: kilojoule.sections.circle

.. autofunction:: kilojoule.sections.tube

.. autofunction:: kilojoule.sections.triangle

.. autofunction:: kilojoule.sections.semicircle

.. autofunction:: kilojoule.sections.polygon

.. autofunction:: kilojoule.sections.I

.. autofunction:: kilojoule.sections.channel

.. autofunction:: kilojoule.sections.tee

.. autofunction:: kilojoule.sections.angle

.. autofunction:: kilojoule.sections.box
```

## Beams

[Beams](../beams.md) is the guide, and lists every result a beam gives. `kj.beams` loads on first use.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.beams.Beam` | a beam on any supports under any loads: `.pin()`, `.roller()`, `.fixed()`, `.force()`, `.load()`, `.moment()`, then `.reactions`, `.V()`, `.M()`, `.deflection()`, `.M_max`, `.sigma_max`, `.plot()`, `.steps()` | [Supports and loads](../beams.md#supports-and-loads) |
| `kj.beams.cantilever`, `kj.beams.simply_supported` | a beam with those supports in place | [Supports and loads](../beams.md#supports-and-loads) |

```{eval-rst}
.. autoclass:: kilojoule.beams.Beam
   :members: pin, roller, fixed, force, load, moment, determinate, reactions, reaction, fixing_moment, V, M, slope, deflection, slope_max, deflection_max, x_deflection_max, sigma_max, tau_max, plot, steps, formulas, table

.. autofunction:: kilojoule.beams.cantilever

.. autofunction:: kilojoule.beams.simply_supported
```

## Columns

[Columns](../columns.md) is the guide, and lists every result a column gives. `kj.columns` loads on first use.

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.columns.Column` | a column with any ends, long or short: `.P_cr`, `.sigma_cr`, `.slenderness`, `.kind`, `.allowable_load()`, `.safety_factor()`, `.stress()`, `.yield_load()`, `.plot()`, `.steps()` | [Making a column](../columns.md#making-a-column) |

```{eval-rst}
.. autoclass:: kilojoule.columns.Column
   :members: axis, kind, transition_slenderness, P_y, allowable_load, safety_factor, stress, yield_load, plot, steps, formulas, table
```
