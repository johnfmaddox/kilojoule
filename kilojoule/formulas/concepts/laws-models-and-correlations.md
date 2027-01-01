---
title: Laws, models and correlations
summary: Every formula in the library is marked as a law, a definition, a model or a correlation. The kind says where the formula comes from, and so how far to trust it. A law or a definition is exact, a model is as good as its assumptions, and a correlation is a fit to measurements that holds only over the range that was measured.
group: Foundations
terms: [empirical correlation, correlation, semi-empirical]
applies_to: [kind=law, kind=definition, kind=model, kind=correlation]
---

# Laws, models and correlations

## Four kinds of formula

Formulas don't all rest on the same ground, and a result is no better than the formula it came from. Each formula's `kind` says what it is:

| Kind | What it is | Examples | What it can be trusted for |
|---|---|---|---|
| law | a principle of physics, or an exact result that follows from one | [First law, closed system](../thermo/closed_system_energy.toml), [Fourier's law](../heat_transfer/fourier_law.toml), [Hagen–Poiseuille](../fluids/hagen_poiseuille.toml) | it's exact for the situation it describes |
| definition | a name and a symbol for a combination of other quantities | [Reynolds number](../fluids/reynolds_number.toml), [thermal efficiency](../thermo/thermal_efficiency.toml) | it can't be wrong, only used for the wrong thing |
| model | a result worked out from the laws for a simplified picture of the real thing | [fin efficiency](../heat_transfer/fin_efficiency.toml), [Otto cycle efficiency](../thermo/otto_efficiency.toml), [van der Waals](../thermo/van_der_waals.toml) | it's as good as its assumptions are for your case |
| correlation | a curve fitted to measurements | [Churchill–Bernstein](../heat_transfer/churchill_bernstein.toml), [Dittus–Boelter](../heat_transfer/dittus_boelter.toml) | inside its range, to within the scatter of the data |

A law has conditions too: the ideal gas law is exact for an ideal gas, and a real gas is only close to one. A model goes further and leaves something out on purpose, such as the temperature difference across a fin's thickness, to get a formula that can be used. Each formula lists its assumptions, and checking them against the problem is up to you.

## Why a correlation has a range

Where the physics is too tangled to solve, as in turbulent flow, someone measures. The results are reduced to [dimensionless groups](dimensionless-groups.md), such as a Nusselt number against a Reynolds number, and a curve is fitted through the points. That curve is the correlation.

Only the measurements stand behind it. Between the points it interpolates, and the points scatter about it, by 10 to 40 percent in convection. Beyond the last point nothing supports it, and the flow may do something new there: turn turbulent, separate, boil. So a correlation states the range it was fitted over, and two correlations for the same case can differ by their scatter and both be right.

![A correlation drawn through scattered measurements: it holds over the range that was measured, within the scatter, and beyond that range nothing stands behind it](figures/correlation_and_data.svg)

## What kiloJoule does with the kind

- **Outside a formula's range**, a calculation warns, or says so under its line in a `%%kilojoule` cell.
- **A law, a definition or a model adds no uncertainty of its own.** Its result is as uncertain as the values put into it. What a model's assumptions cost isn't counted.
- **A correlation adds the scatter its source reports**, shown as a second ±, marked *corr*, beside the one from the inputs. Where no figure has been published, the formula says so and adds nothing, and the result is less certain than it looks.

[Uncertainty](../../../docs/uncertainty.md#correlations) has the details, and [Formulas](../../../docs/formulas.md) says how to find and use a formula.
