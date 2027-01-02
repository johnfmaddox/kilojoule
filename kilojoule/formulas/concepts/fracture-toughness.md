---
title: Stress intensity factor and fracture toughness
summary: The stress intensity factor measures how severely a crack is loaded, from the stress on the part and the size of the crack. The crack grows when it reaches the fracture toughness, a property of the material.
group: Solid mechanics
symbol: K_I
terms: [stress intensity factor, stress intensity, fracture toughness, crack]
applies_to: [solids.topic=fracture]
formulas: [solids.stress_intensity_factor, solids.griffith_fracture_stress]
builds_on: [stress-concentration, strain-energy]
---

# Stress intensity factor and fracture toughness

## A crack is not a notch

A notch raises the [stress](stress.md) by a [stress concentration factor](stress-concentration.md) that grows as the notch gets sharper. A crack is as sharp as anything can be. In an elastic material the stress at its tip has no limit, so comparing a peak stress with a strength says nothing: by that test every cracked part would fail under any load. Cracked parts plainly do carry load, so a different measure is needed.

## The stress intensity factor

Close to the tip of any crack that is being pulled open, the stress has the same pattern: it grows as one over the square root of the distance from the tip. Only the strength of the pattern changes from one case to the next. That one number is the [stress intensity factor](../solids/stress_intensity_factor.toml):

$$
K_I = Y \sigma \sqrt{\pi a}
$$

Here $\sigma$ is the stress on the part away from the crack, $a$ is the crack's length (half of it, for a crack inside the part), and $Y$ is a factor near 1 for the shape of the part and the place of the crack. The subscript I stands for the opening mode. The units are a stress times the square root of a length, $\mathrm{MPa\thinspace\sqrt{m}}$.

![A crack through a plate in tension: in the middle of a wide plate, at an edge, and in a plate of finite width](../solids/figures/crack_geometries.svg)

So the stress and the crack size count together. A long crack under a low stress is as dangerous as a short one under a high stress.

## Fracture toughness

The crack grows, fast and without warning, when $K_I$ reaches a critical value. That value is the fracture toughness, $K_{Ic}$, measured on a cracked specimen thick enough to be in [plane strain](plane-stress-and-plane-strain.md). It is a property of the material, separate from its strength. Making a steel stronger usually lowers its toughness, so a high-strength part tolerates a much smaller crack.

The criterion can be read three ways: the stress a part with a known crack can carry, the largest crack that is safe at a known stress, or the toughness a material needs. The second is what an inspection has to find.

## The energy view

Griffith looked at the same event as an exchange of energy. A crack grows when the [strain energy](strain-energy.md) released by its growth is enough to make the new surfaces. That gives a [fracture stress](../solids/griffith_fracture_stress.toml) that falls as the square root of the crack's length. The [energy release rate](../solids/energy_release_rate.toml) and the stress intensity factor are two forms of the same criterion.

## Limits

The analysis assumes the material is elastic except in a small [plastic zone](../solids/crack_tip_plastic_zone.toml) at the tip. It fits high-strength and brittle materials well, and tough ductile ones only in thick sections. Under a load that repeats, a crack grows at values of $K_I$ far below the toughness: see [fatigue](fatigue.md).

![The stress ahead of a crack tip, cut off by a plastic zone at the yield strength](../solids/figures/crack_tip.svg)
