---
title: Stress concentration
summary: The rise of stress near a hole, a notch, a fillet or any sudden change of shape, well above the average stress on the section. A stress concentration factor gives the ratio of the peak to the nominal stress.
group: Solid mechanics
symbol: K_t
terms: [stress concentration, stress concentration factor, stress raiser, "Saint-Venant's principle"]
applies_to: [solids.topic=stress concentration]
formulas: [solids.stress_concentration_factor, solids.elliptical_hole_factor]
builds_on: [stress]
---

# Stress concentration

## Where the simple formulas fail

The formulas for bars, shafts and beams give the [stress](stress.md) on a section of constant shape. Where the shape changes suddenly, the force has to flow around the change, and it crowds at the edge of it. Beside a hole, at the root of a notch or in the corner of a shoulder, the stress is several times the average. Such a feature is called a stress raiser.

![A notch in a bar, with the stress at its root rising above the nominal stress](../solids/figures/notch.svg)

## The factor

The [stress concentration factor](../solids/stress_concentration_factor.toml), $K_t$, is the largest stress at the feature divided by a nominal stress, the one a simple formula gives:

$$
\sigma_{max} = K_t\thinspace\sigma_{nom}
$$

$K_t$ depends on the shape alone, not on the size of the part or its material, while the material stays elastic. Always check which section the nominal stress is defined on, the whole one or the one left at the notch. A small round hole in a wide plate in tension has $K_t = 3$. For an [elliptical hole](../solids/elliptical_hole_factor.toml) it is $1 + 2a/b$, which grows without limit as the hole flattens toward a crack. The sharper the notch, the higher the peak.

![A plate with a round hole in tension, with the stress at the hole's edge three times the stress far from it](../solids/figures/plate_with_hole.svg)

## It is local

The raised stress dies away within a distance about the size of the feature. This is a case of Saint-Venant's principle: two loadings with the same resultant give the same stresses at a distance from where they are applied, about as far away as the section is wide. The same principle is why $P/A$ is right for a bar a short way from its grips, however the load is put on.

## When it matters

- **A ductile material under a steady load** yields at the peak, the stress there stops rising, and the rest of the section takes up the load. The concentration does little harm and is often left out.
- **A brittle material** can't yield, and it breaks when the peak stress reaches its [strength](strength-and-factor-of-safety.md). The full factor applies.
- **A load that repeats** starts a crack at the peak even in a ductile material. Most [fatigue](fatigue.md) failures start at a stress raiser.
- **A crack** is the limit of a sharp notch, where $K_t$ no longer has a meaning. The [stress intensity factor](fracture-toughness.md) takes its place.
