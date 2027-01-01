---
title: Strength and the factor of safety
summary: A material's strength is the stress at which it fails, by yielding for good or by breaking. The factor of safety is how many times larger the strength is than the stress a part carries.
group: Solid mechanics
symbol: n
terms: [yield strength, ultimate strength, tensile strength, factor of safety, safety factor, allowable stress, brittle]
applies_to: [solids.material=ductile, solids.material=brittle]
formulas: [solids.factor_of_safety]
builds_on: [stress, hookes-law]
---

# Strength and the factor of safety

## What a tension test gives

Pull a bar of the material until it breaks, and record the [stress](stress.md) against the [strain](strain.md). The curve starts as the straight line of [Hooke's law](hookes-law.md). Two stresses read from it are the material's strengths.

- **Yield strength**, $S_y$: the stress at which the material starts to deform for good. Many metals have no sharp yield point, so it is taken where a line parallel to the elastic slope, offset by a strain of 0.2 %, meets the curve.
- **Ultimate strength**, $S_{ut}$, also called the tensile strength: the largest stress on the curve, counted on the bar's first area.

![A stress-strain curve of a ductile metal with its yield strength and ultimate strength marked](../solids/figures/stress_strain_curve.svg)

## Ductile and brittle

A ductile material, such as mild steel or aluminum, stretches by many percent between yielding and breaking. It gives warning, and it yields by shear, so its strength in compression is about the same as in tension. For a ductile part, failure usually means yielding, and the yield strength is the one to compare with.

A brittle material, such as cast iron, glass or concrete, breaks with almost no permanent deformation. It has no yield strength to speak of. It is much stronger in compression than in tension, so it has two strengths, $S_{ut}$ and $S_{uc}$, and it is sensitive to notches and cracks. The two kinds need different [failure criteria](../solids/theory/failure.md).

## Factor of safety

The [factor of safety](../solids/factor_of_safety.toml) is the ratio of the strength to the stress the part carries:

$$
n = \frac{S}{\sigma}
$$

A part with $n = 2$ could carry twice its load before it fails, in the way that $S$ stands for. Turned around, the allowable stress is the strength divided by the factor of safety that the design calls for. The factor covers what the analysis doesn't know: loads larger than expected, material weaker than the handbook's, stresses the model leaves out. How large it should be is set by the consequences of failure and by codes, not by mechanics.

## One number for a state of stress

A tension test loads the material in one direction. A real part often has stresses in several directions at once, and the strength still comes from the tension test. A [yield criterion](yield-criteria.md) turns the state of stress into one equivalent stress to compare with it. Under loads that repeat, a part fails well below either strength: see [fatigue](fatigue.md).
