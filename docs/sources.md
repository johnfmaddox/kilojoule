---
title: Sources
status: draft
updated: 2026-12-31
---

# Sources

A notebook's last cell can list every source its solution used: the equations and correlations, the property data and the software. Each entry says what it was used for.

```python
kj.Sources()
```

> [!example] A notebook with water, air and a Nusselt-number correlation
>
> **Equations and correlations**
>
> - F. W. Dittus and L. M. K. Boelter (1930). Heat Transfer in Automobile Radiators of the Tubular Type. *University of California Publications in Engineering* 2, 443-461. <https://doi.org/10.1016/0735-1933(85)90003-X> *Used for: Dittus–Boelter.*
>
> **Properties**
>
> - B. J. McBride, M. J. Zehe and S. Gordon (2002). NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual Species. … *Used for: air (h, s).*
> - W. Wagner and A. Pruß (2002). The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use. *J. Phys. Chem. Ref. Data* 31, 387-535. <https://doi.org/10.1063/1.1461829>\
>   *Used for: water (h, s).*\
>   *States table only: water (v, u, x).*
>
> **Software**
>
> - kiloJoule 0.7.0: J. F. Maddox (2027). kiloJoule, version 0.7.0. Python package. <https://github.com/johnfmaddox/kilojoule>
> - CoolProp 8.1.0: I. H. Bell, J. Wronski, S. Quoilin and V. Lemort (2014). … *Used for: water.*
> - Pint 0.26.2: Pint (2012-2026). … *Used for: units.*
> - NumPy 2.5.5: C. R. Harris, K. J. Millman, S. J. van der Walt et al. (2020). … *Used for: property fits.*
> - pandas 3.1.2: W. McKinney (2010). … *Used for: tables.*

## What's listed

kiloJoule keeps a record as the notebook runs. `kj.setup()` clears it, so a notebook run from the top lists what that run used.

- **Properties.** Each property a property object evaluated, with the source of that property. CoolProp fluids cite the papers CoolProp implements for each fluid: water's equation of state is Wagner and Pruß (2002), and its viscosity is Huber et al. (2009), listed only if a viscosity was evaluated. Ideal gases cite NASA Glenn's coefficients, solids and kiloJoule's own liquids cite the correlation for each property, and humid air cites ASHRAE RP-1485. Humid air's viscosity and conductivity cite the mixing rule CoolProp uses, from Tsilingiris (2008) and Wilke (1950), and the dry air (Lemmon and Jacobsen 2004) and water (Huber et al. 2009, 2012) papers behind it. CoolProp evaluates the water vapor in that mixture as saturated vapor at the total pressure rather than at the air's temperature; the difference is under 1% below 40 °C and up to about 3% for saturated air at 60 to 90 °C. A property kiloJoule works out from others (a Prandtl number, a kinematic viscosity) cites the sources of each part.
- **Equations and correlations.** Each formula from `kj.formulas` that's called, inside `%%kilojoule` or out, or shown by a `#= formulas.NAME` line, with every source it cites. That includes those a course set adds, such as a textbook's equation number. Looking a formula up, with `kj.formulas.search(...)` or by displaying it, cites nothing.
- **Software.** kiloJoule, and each library that worked something out or drew something for the solution, with its version, the paper its authors ask users to cite, and what it was used for. A library that's only loaded isn't listed: see [below](#which-software-is-listed).

## Used, or only in the states table

`states.fix()` looks up every property the table shows, so the table holds values the solution never uses. Those are listed apart: each entry has a line for what was used and a line, *States table only*, for what `fix()` looked up and nothing read.

A value `fix()` stored counts as used once:

- the notebook's own code reads it: `specific_enthalpy[2]` in a calculation, a `%%kilojoule` line, a print or a check; `states[2, 'specific_enthalpy']`; a range or a whole column iterated (`sum(specific_volume[1:4])`, `for v in h`);
- the notebook reads a change made from it: `Delta_specific_enthalpy[2, 3]` uses `specific_enthalpy[2]` and `specific_enthalpy[3]`;
- the state is drawn on a property diagram (`plot_state`, `plot_process`): the diagram's two axes.

kiloJoule's own displays don't count: `kj.Summary()`, `Summary(specific_enthalpy[1:4])`, a table shown, the report `fix()` prints. A value the notebook sets itself (`temperature[1] = …`, a property given to `fix()`) has no source to cite. If the notebook replaces a value `fix()` stored, the old value's source drops out.

Entries are sorted by first author within each section, and cited author–year, the way the notes under `%%kilojoule` lines cite them.

A value copied by hand from a table, or a constant typed into a cell, isn't recorded: cite it in the notebook's text.

kiloJoule's own entry comes from `CITATION.cff` at the root of its repository, the file GitHub's "Cite this repository" button reads: its authors, and the version and date of the release it names. The build copies the file into the package, so an installed kiloJoule reads the same entry.

## Which software is listed

kiloJoule loads several libraries, and an `import` at the top of a notebook loads more. A library is listed only when the solution has something from it:

- **The solver** lists what gave the solution. It tries symbols first, with SymPy, and goes on to a numeric method where that finds nothing: then SciPy is listed, and SymPy isn't. Equations it couldn't solve list nothing. For a differential equation that's integrated numerically, SymPy is listed too, for rearranging it.
- **A property, a formula or a tool** lists what worked its value out: CoolProp for water, NumPy for an ideal gas's fit, SciPy where a formula is solved for a symbol that isn't alone on one side.
- **The states and processes tables** are there from the start. pandas, which lays them out, is listed once a table with values in it is shown, or a state that `states.fix()` reports.
- **The notebook's own code** lists the libraries it calls, any that's installed and not only those kiloJoule uses. `import scipy.optimize` alone lists nothing, and neither does a function that uses it until the function is called. A file of your own that the notebook imports isn't listed, but the libraries it uses are.

Python itself, and what runs the notebook (IPython and Jupyter), aren't listed. Nor is what kiloJoule does beside the solution: checking a result, following its uncertainty to first order, laying out an equation. [Monte Carlo](uncertainty.md#monte-carlo) trials are listed, under NumPy.

> [!note] Two things to know
>
> - What the notebook's own code uses is told from the names in it, so a call under an `if` that wasn't true is listed too.
> - Changing a cell and running it again leaves what it used before in the list. Run the notebook from the top for a list of what it uses now.

`software=` chooses otherwise:

| Call | Lists |
| --- | --- |
| `kj.Sources()` | the libraries the solution used |
| `kj.Sources(software="data")` | those that supplied property values only: CoolProp and PYroMat |
| `kj.Sources(software="all")` | those used, and the rest of the ones kiloJoule works with that are loaded |
| `kj.Sources(software=None)` | no software |

## Estimated uncertainties

A property value carries the [uncertainty](uncertainty.md#properties) its source reports. Where a source states none for a property, the value carries kiloJoule's own estimate instead, and the list ends with a section, **Estimated uncertainties**, that names each one: the substance, the kind of property, the estimate, and the source that states none. So a notebook's last cell says which of its numbers rest on a figure that isn't the source's. `kj.Sources().estimates` has the same as a dictionary.

## Correlations' uncertainties

A correlation adds the [scatter its source states](uncertainty.md#correlations) to a result, and that source is listed too, marked *(uncertainty)*. Where no published figure was found nothing is added, and a last section, **Correlations with no uncertainty stated**, names each one the notebook used. `kj.Sources().unstated` has the same as a dictionary.

## Other forms

| Call | Gives |
| --- | --- |
| `kj.Sources()` | the list, shown as Markdown in a notebook |
| `print(kj.Sources())` | the same as plain text |
| `kj.Sources().bibtex()` | every entry as BibTeX, for a `.bib` file |
| `kj.Sources().references` | the `Reference` objects (see `kilojoule.references`) |

`kj.Sources()` is a snapshot: sources used after the cell runs aren't in it until it runs again.

A property object's own sources, whether or not they've been used, are in its `.source` (readable text) and `.references`:

```python
water = kj.realfluid.Properties("water")
print(water.source)
```
