---
title: Mixtures, reactions and equilibrium
updated: 2026-12-27
---

# Mixtures, reactions and equilibrium

Mixtures as substances of their own, reactions between ideal gases, and chemical equilibrium. The guides are [Substances](../substances.md#mixtures-of-your-own) for mixtures and [State and process tables](../tables.md#reactions) for reactions in the tables.

## Mixtures

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.Mixture` | a mixture of substances, used as one substance | [Mixtures of your own](../substances.md#mixtures-of-your-own) |

```{eval-rst}
.. autoclass:: kilojoule.Mixture
   :members: mole_fractions, mass_fractions, molar_mass, components
```

## Reactions

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.reactions.Reaction` | a reaction between ideal gases, written as text | [Reactions](../tables.md#reactions) |
| `kj.reactions.complete()` | complete combustion of a fuel with air, as a reaction | [Reactions](../tables.md#reactions) |
| `kj.reactions.Kp()`, `kj.reactions.ln_Kp()` | a reaction's equilibrium constant at a temperature | [Equilibrium constants](../combustion-tables.md#equilibrium-constants) |
| `kj.reactions.T()` | the temperature at which a reaction has a given equilibrium constant | [Equilibrium constants](../combustion-tables.md#equilibrium-constants) |
| `kj.reactions.gases()` | the gases a reaction can include | |

```{eval-rst}
.. autoclass:: kilojoule.reactions.Reaction
   :members: delta_h, delta_s, delta_g, ln_Kp, Kp, T

.. autofunction:: kilojoule.reactions.complete

.. autofunction:: kilojoule.reactions.Kp

.. autofunction:: kilojoule.reactions.ln_Kp

.. autofunction:: kilojoule.reactions.T

.. autofunction:: kilojoule.reactions.gases
```

## Equilibrium

| Name | What it does | Guide |
| --- | --- | --- |
| `kj.equilibrium()` | the composition of an ideal-gas mixture at chemical equilibrium | [Equilibrium](../tables.md#equilibrium) |

```{eval-rst}
.. autofunction:: kilojoule.equilibrium

.. autoclass:: kilojoule.reactions.Equilibrium
```
