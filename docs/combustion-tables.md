# Combustion tables

kiloJoule includes property tables for combustion and chemical equilibrium, built from public data:

- **formation**: enthalpy of formation, Gibbs function of formation, absolute entropy and molar mass at 25 °C and 1 bar, for 94 fuels, oxidizers and products (134 rows: liquid and solid fuels have a gas row too, where there is data for it).
- **fuels**: molar mass, density, enthalpy of vaporization, specific heat, and higher and lower heating values of 81 fuels.
- **Ideal gases**: enthalpy, internal energy, absolute entropy and specific heat against temperature, up to 6000 K, for 37 gases: the products of combustion and their dissociation, and the fuels that are gases at room temperature. One table per gas.
- **air**: the same per kg of dry air, with the relative pressure and relative specific volume for isentropic processes.
- **Kp**: the equilibrium constant of formation of each of those gases, which gives Kp of any reaction among them.

```python
from kilojoule.tables import combustion

A26 = combustion.Table("formation")
A27 = combustion.Table("fuels")
CO2 = combustion.Table("CO2")
A28 = combustion.Table("Kp")

A26.ho_f_molar("CO2")              # -393,508 kJ/kmol
A26.ho_f_molar("H2O", "l")         # liquid water: give the phase
A26.so_molar("Methane")            # by name works too
A27.HHV("CH4")                     # 55,513 kJ/kg
A27.HHV("Isooctane")               # 47,811 kJ/kg
CO2.h_molar(T)                     # interpolated in T
A28.ln_Kp("CO2 <-> CO + 1/2 O2", T=T)
```

The columns have the same names as the textbook's Tables A-17 to A-28 (Çengel and Boles), so a notebook written for those works with these after one change to how each table is opened, and needs no copy of the textbook's data. The tables name each substance the same way.

For equilibrium constants, `kilojoule.reactions` is the recommended method (see "Equilibrium constants" below): it computes Kp of any reaction from the gases' Gibbs functions, at any temperature, with no table to interpolate.

## Moving from `Cengel.Table`

kiloJoule no longer ships Çengel and Boles's tables, which are under copyright. `kilojoule.tables.Cengel` is deprecated: importing it warns with `KilojouleDeprecationWarning` and the instructions below, and `Cengel.Table` opens the public replacement of each table, with a warning that names it:

| `Cengel.Table` | Opens instead                                         |
| -------------- | ----------------------------------------------------- |
| `"A1"`         | realfluid (CoolProp): `M`, `R` and the critical point |
| `"A17"`        | `combustion.Table("air")`                             |
| `"A18"`        | `combustion.Table("N2")`                              |
| `"A19"`        | `combustion.Table("O2")`                              |
| `"A20"`        | `combustion.Table("CO2")`                             |
| `"A21"`        | `combustion.Table("CO")`                              |
| `"A22"`        | `combustion.Table("H2")`                              |
| `"A23"`        | `combustion.Table("H2O")`                             |
| `"A24"`        | `combustion.Table("O")`                               |
| `"A25"`        | `combustion.Table("OH")`                              |
| `"A26"`        | `combustion.Table("formation")`                       |
| `"A27"`        | `combustion.Table("fuels")`                           |
| `"A28"`        | `combustion.Table("Kp")`                              |

Any other table raises `MissingDataFileError`. `Cengel.Table(file=...)` still reads a copy of a table you have, for now.

To move a notebook, open the new tables directly:

```python
from kilojoule.tables import combustion

A26 = combustion.Table("formation")
A27 = combustion.Table("fuels")
N2 = combustion.Table("N2")
CO2 = combustion.Table("CO2")
```

The recommended method, though, is the **realfluid** library. It evaluates each fluid's reference equation of state at the state you give, instead of interpolating along one pressure in a table, and covers about 120 fluids:

```python
from kilojoule import realfluid

air = realfluid.Properties("Air")
air.M, air.R, air.T_critical, air.p_critical   # was Table A-1
N2 = realfluid.Properties("Nitrogen")
N2.h_molar(T=T, p=p)
N2.s_molar(T=T, p=p)
```

> [!warning] realfluid in combustion problems
>
> realfluid's zero for h and s differs from one fluid to another, so use it for changes such as $\bar h(T) - \bar h(T_0)$, and the tables for absolute entropies and Gibbs functions. Water at 25 °C and 1 atm is a liquid in realfluid, and it has no O or OH. For Kp, use `kilojoule.reactions`.

The values differ slightly from the textbook's. They come from the NASA Glenn database rather than the JANAF tables, and entropies are for 1 bar rather than 1 atm (see "Sources" below).

## Fuels

- **Alkanes**: methane through n-dodecane, with isobutane, isopentane, neopentane, isohexane, 2-methylhexane and isooctane.
- **Cycloalkanes**: cyclopropane, cyclobutane, cyclopentane, cyclohexane.
- **Alkenes and alkynes**: ethylene, propylene, the four butenes, 1-pentene to 1-octene, 1,3-butadiene, acetylene, propyne, allene, 1-butyne, 2-butyne.
- **Aromatics**: benzene, toluene, ethylbenzene, the three xylenes, styrene, naphthalene.
- **Alcohols, ethers and carbonyls**: methanol, ethanol, 1- and 2-propanol, 1-butanol, dimethyl and diethyl ether, ethylene oxide, acetone, propanal, propylene oxide, propylene glycol.
- **Biodiesel components**: methyl palmitate, stearate, oleate, linoleate and linolenate.
- **Blends**: gasoline, diesel No. 1 and No. 2, natural gas (see "Gasoline, diesel and natural gas" below).
- **Jet and rocket fuels**: Jet-A, JP-4, JP-5, JP-7, JP-10, RP-1, hydrazine, monomethylhydrazine, unsymmetrical dimethylhydrazine, nitromethane.
- **Others**: carbon (graphite), hydrogen, carbon monoxide, ammonia.

Each fuel's row is for the phase it has at 25 °C and 1 atm, except propane and n-butane, which are listed as the liquids they are stored as (as in the textbook table). The blends and the kerosenes JP-4, JP-5, JP-7 and RP-1 are given per carbon atom (JP-4 is CH1.94, gasoline CH1.85).

## Lookups

Each column is a lookup method. Give the row by name, formula or phase, or by keyword:

```python
A26.ho_f_molar("Toluene", "l")
A26.ho_f_molar("C7H8", "l")
A26.ho_f_molar(formula="C7H8", phase="l")
```

- A formula can be written in any order or grouping: `CH4O` finds methanol, which the tables list as `CH3OH`, and `CH3C(CH3)2CH3` finds neopentane.
- An argument that matches no row raises `ValueError`. For example, `A26.ho_f_molar("C3H8", "l")` raises because propane is listed as a gas only.
- A value a row doesn't have is NaN: the density of a gas, the density of a fuel CoolProp has no model of, or the entropy and Gibbs function of a fuel whose absolute entropy isn't published.

### Isomers and phases

Some lookups have more than one answer. The table then uses a default and warns with `AmbiguousSubstanceWarning`, which says what it used and how to choose:

```python
A27.HHV("C8H18")
# AmbiguousSubstanceWarning: C8H18 could be n-Octane or Isooctane; using n-Octane.
# Give the name to choose, e.g. HHV('Isooctane')
A26.ho_f_molar("H2O")
# AmbiguousSubstanceWarning: H2O is listed as gas and liquid; using the gas.
# Give the phase to choose, e.g. ho_f_molar('H2O', 'l')
```

- **A formula several isomers share** gives the first listed: the isomer the textbook table lists (ethylbenzene for `C8H10`), else the straight-chain isomer (n-pentane for `C5H12`, though the textbook lists isopentane first), else the most common. A formula written as the table writes it for one substance doesn't warn: `C2H5OH` is ethanol and `CH3OCH3` is dimethyl ether, but `C2H6O` could be either.
- **A substance listed in more than one phase** gives the gas row. Give the phase when you mean the liquid or solid.

The warning repeats every time the lookup runs, so a re-run cell shows it again. The defaults:

| Formula             | Default       | Others                                          |
| ------------------- | ------------- | ----------------------------------------------- |
| `C2H6O`             | ethanol       | dimethyl ether                                  |
| `C3H4`              | propyne       | allene                                          |
| `C3H6`              | propylene     | cyclopropane                                    |
| `C3H6O`             | acetone       | propanal, propylene oxide                       |
| `C3H7OH` (`C3H8O`)  | 1-propanol    | 2-propanol                                      |
| `C4H6`              | 1,3-butadiene | 1-butyne, 2-butyne                              |
| `C4H8`              | 1-butene      | cis- and trans-2-butene, isobutene, cyclobutane |
| `C4H10`             | n-butane      | isobutane                                       |
| `C4H10O`            | 1-butanol     | diethyl ether                                   |
| `C5H10`             | 1-pentene     | cyclopentane                                    |
| `C5H12`             | n-pentane     | isopentane, neopentane                          |
| `C6H12`             | 1-hexene      | cyclohexane                                     |
| `C6H14`             | n-hexane      | isohexane                                       |
| `C7H16`             | n-heptane     | 2-methylhexane                                  |
| `C8H10`             | ethylbenzene  | o-, m- and p-xylene                             |
| `C8H18`             | n-octane      | isooctane                                       |

## Ideal gases and air

Each ideal-gas table is opened by the gas's formula or name, whatever its case: `combustion.Table("N2")`, `combustion.Table("Nitrogen")`. A formula several of the gases share gives the default isomer, with a warning, as in the formation table. The gases are:

- **Products and their dissociation**: N2, O2, Ar, CO2, CO, H2, H2O, O, OH, H, N, NO, NO2, N2O.
- **Gaseous fuels**: hydrogen, carbon monoxide, ammonia, methane, ethane, propane, n-butane, isobutane, neopentane, ethylene, propylene, the four butenes, 1,3-butadiene, acetylene, propyne, allene, 1-butyne, 2-butyne, cyclopropane, cyclobutane, dimethyl ether and ethylene oxide.

`combustion.ideal_gases()` lists their names. Each table runs from 200 K (298.15 K for most fuels, where NASA's data starts) to 6000 K, in steps of 10 K to 1000 K, 20 K to 3000 K and 50 K above, and includes 298.15 K itself.

```python
N2 = combustion.Table("N2")
N2.h_molar(T)                  # interpolated in T
N2.T(h_molar=h)                # or the other way
air = combustion.Table("air")
air.p_r(T_2) / air.p_r(T_1)    # p_2/p_1 along an isentrope
```

As in textbook ideal-gas tables, **enthalpy is zero at 0 K**, so an energy balance uses $\bar h_f^\circ + (\bar h - \bar h^\circ)$, with $\bar h_f^\circ$ from the formation table and $\bar h^\circ$ the table's value at 298.15 K. The entropy `so_molar` is the absolute entropy at 1 bar, the same as the formation table's at 25 °C. At pressure $p$, or partial pressure $p$ in a mixture, $\bar s = \bar s^\circ - R_u \ln(p / 1\ \text{bar})$.

Straight lines between rows stay within 1.1 kJ/kmol of NASA's fits for the products (16 kJ/kmol for the larger fuels) and within 0.013 kJ/(kmol·K) for entropy. Each file's header gives its own figure.

The **air** table is dry air as NASA defines it, an ideal-gas mixture of N2, O2, Ar and CO2 with $M$ = 28.965 kg/kmol. It is per kg, with the absolute entropy (entropy of mixing included) and these relative values, both 1 at 25 °C:

- `p_r`, the relative pressure: along an isentrope $p_2/p_1 = p_{r2}/p_{r1}$.
- `v_r`, the relative specific volume: along an isentrope $v_2/v_1 = v_{r2}/v_{r1}$.

The textbook's `p_r` and `v_r` have other scales, so only their ratios compare.

## Equilibrium constants

**`kilojoule.reactions`** computes the equilibrium constant of any balanced reaction among the ideal gases NASA has fits for, from each gas's Gibbs function. That's more than 1,200 gases, the ones above and every other gas in the [substance registry](substances.md) with NASA data, written by formula or by name (`"isooctane"`, `"carbon_dioxide"`). Nothing is interpolated, and temperatures can be arrays:

```python
from kilojoule import reactions

reactions.ln_Kp("O2 <-> 2 O", T)
reactions.Kp("CO + H2O <-> CO2 + H2", T)
reactions.T("N2 <-> 2 N", ln_Kp=-5)   # the temperature at which ln Kp = -5

dissociation = reactions.Reaction("CO2 <-> CO + 1/2 O2")
dissociation.ln_Kp(T)
dissociation.T(Kp=0.1)        # the temperature at which Kp = 0.1
dissociation.delta_h(T)       # enthalpy of reaction
dissociation.delta_g(T), dissociation.delta_s(T)
```

The **Kp table** gives the same values by interpolation, for notebooks written around the textbook's Table A-28. It lists $\ln K_f$ for each gas: the equilibrium constant of its formation from the elements in their reference states (graphite, and gaseous H2, O2, N2 and Ar). For any reaction, $\ln K_p = \sum_i \nu_i \ln K_{f,i}$, with $\nu_i$ positive for products and negative for reactants, so the table answers any reaction, not just the textbook's seven:

```python
A28 = combustion.Table("Kp")
A28.ln_Kp("O2<->2O", T=T)
A28.Kp("CO + H2O <-> CO2 + H2", T)
A28.T(reaction="N2<->2N", ln_Kp=-12.67)
A28.ln_Kf("CO2", T)
```

A reaction's terms can be grouped in parentheses, as a stream of several species is: `"C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18.8 N2"`; `Reaction.reactants` and `.products` keep the groups. `reactions.complete("C3H8", air=1.5)` writes out complete combustion with air. A reaction on a process fills its states' species and sums their enthalpies on the formation basis: see [Tables](tables.md#reactions). `kj.equilibrium` finds a mixture's equilibrium composition, and its adiabatic flame temperature, by minimizing the Gibbs function over these gases: see [Tables](tables.md#equilibrium).

Straight lines between its rows give $\ln K_p$ of the textbook's dissociation reactions within 0.02 above 1000 K, and within 0.35 below it, where $\ln K_p$ changes fastest. Compounds of carbon start at 298.15 K, where NASA's data for graphite starts.

Both write a reaction with formulas or one-word names (`"Propylene"`, `"Cyclopropane"`), with `<->`, `<=>`, `->`, `=`, `⇌` or `→` for the arrow, and whole, fractional or decimal coefficients. A reaction reversed or multiplied through gives $\ln K_p$ negated or multiplied in turn. A reaction that doesn't balance, or names a gas with no data, raises `ValueError`.

$K_p$ is for partial pressures relative to **1 bar**:

$$K_p = \frac{(p_C/p_0)^{\nu_C}\thinspace (p_D/p_0)^{\nu_D}}{(p_A/p_0)^{\nu_A}\thinspace (p_B/p_0)^{\nu_B}}, \qquad p_0 = 1\ \text{bar}$$

For pressures in atm, give the reaction that standard pressure, `reactions.Reaction(..., p0=Quantity(1, "atm"))`, or subtract $\Delta\nu \ln(1.01325)$ from the table's $\ln K_p$, where $\Delta\nu$ is the change in moles of gas. The textbook's Table A-28, from the JANAF tables, is on the 1 bar basis too.

## Columns

**formation**

| Column       | Units          | Meaning                                       |
| ------------ | -------------- | --------------------------------------------- |
| `substance`  |                | name                                          |
| `formula`    |                | chemical formula, e.g. `CH3OH`                |
| `phase`      |                | `s`, `l` or `g`                               |
| `M`          | kg/kmol        | molar mass                                    |
| `ho_f_molar` | kJ/kmol        | enthalpy of formation                         |
| `go_f_molar` | kJ/kmol        | Gibbs function of formation                   |
| `so_molar`   | kJ/(kmol·K)    | absolute entropy at 1 bar                     |

**fuels**

| Column    | Units      | Meaning                                                                                |
| --------- | ---------- | -------------------------------------------------------------------------------------- |
| `fuel`    |            | name                                                                                   |
| `phase`   |            | the phase the heating values are for                                                   |
| `formula` |            | chemical formula, as in the formation table                                            |
| `M`       | kg/kmol    | molar mass                                                                             |
| `density` | kg/L       | at 1 atm and 20 °C (propane and n-butane: saturated liquid at 20 °C)                  |
| `h_fg`    | kJ/kg      | enthalpy of vaporization: at 25 °C for liquids, at 1 atm and the boiling point for gases |
| `c_p`     | kJ/(kg·K)  | specific heat at 20 °C; ideal-gas value for gases                                      |
| `HHV`     | kJ/kg      | higher heating value at 25 °C (liquid water in the products)                           |
| `LHV`     | kJ/kg      | lower heating value at 25 °C (water vapor in the products)                             |

**Ideal gases** (one table per gas)

| Column      | Units       | Meaning                                 |
| ----------- | ----------- | --------------------------------------- |
| `T`         | K           | temperature                             |
| `h_molar`   | kJ/kmol     | enthalpy, zero at 0 K                   |
| `u_molar`   | kJ/kmol     | internal energy, $\bar h - R_u T$       |
| `so_molar`  | kJ/(kmol·K) | absolute entropy at 1 bar               |
| `c_p_molar` | kJ/(kmol·K) | specific heat                           |

**air**

| Column | Units     | Meaning                                       |
| ------ | --------- | --------------------------------------------- |
| `T`    | K         | temperature                                   |
| `h`    | kJ/kg     | enthalpy, zero at 0 K                         |
| `u`    | kJ/kg     | internal energy, $h - RT$                     |
| `so`   | kJ/(kg·K) | absolute entropy at 1 bar                     |
| `p_r`  |           | relative pressure, 1 at 25 °C                 |
| `v_r`  |           | relative specific volume, 1 at 25 °C          |
| `c_p`  | kJ/(kg·K) | specific heat at constant pressure            |
| `c_v`  | kJ/(kg·K) | specific heat at constant volume              |
| `gamma`|           | ratio of specific heats, $c_p/c_v$            |

**Kp**

| Column    | Units | Meaning                                                            |
| --------- | ----- | ------------------------------------------------------------------ |
| `species` |       | the gas's name, as in the formation table                          |
| `formula` |       | its formula                                                        |
| `T`       | K     | temperature                                                        |
| `ln_Kf`   |       | ln of the equilibrium constant of its formation, for $p_0$ = 1 bar |

Its lookups are `ln_Kf(gas, T)`, `ln_Kp(reaction, T)`, `Kp(reaction, T)` and `T(reaction, ln_Kp=...)` or `T(reaction, Kp=...)`.

## Sources

- **The NASA Glenn thermodynamic database** (B. J. McBride, M. J. Zehe and S. Gordon, *NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual Species*, NASA/TP-2002-211556), from the `thermo.inp` file distributed with [NASA CEA](https://github.com/nasa/cea) under the Apache License 2.0: most gases, graphite, the liquids it has data for at 25 °C, and the jet, rocket and hydrazine fuels.
- **The [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/)** (SRD 69): measured values for substances NASA lacks or has only as gases, among them the larger alkanes, the xylenes, the 1-alkenes and alcohols as liquids, and the biodiesel esters. The esters' enthalpies of formation come from their measured heats of combustion (Freedman, Bagby, et al., 1989), so their heating values are the measured ones. `tools/build_combustion_tables.py` cites the source of each value.
- **[CoolProp](http://www.coolprop.org)**'s reference equations of state: a phase neither database has, from the other phase and the residual enthalpy and entropy of the liquid (for example liquid propane, cyclohexane and acetone); and the densities, specific heats of liquids and enthalpies of vaporization.
- **Heating values**: computed from the formation table, except for the blends below.
- **Ideal-gas, air and Kp tables**: NASA's fits, evaluated at each temperature. Air is NASA's mixture of N2, O2, Ar and CO2 (Gordon, 1982), which matches NASA's own entry for air and reaches down to 200 K.

The values are for a **1 bar** standard state, like the NASA and NIST data. A table that uses 1 atm gives each gas an absolute entropy 0.11 kJ/(kmol·K) lower, $R_u \ln(1.01325)$; enthalpies don't change. Older tables built from 1970s JANAF and API data differ by a few hundred kJ/kmol for most species, and by up to about 2,200 kJ/kmol for a few whose data has since been revised, such as OH and acetylene.

The ideal-gas tables match the JANAF tables to within 5 kJ/kmol and 0.01 kJ/(kmol·K) for N2, O2, CO2, CO, H2 and H2O at 1000 K. Above that, NASA's water vapor comes from a newer calculation (Woolley, 1987), and its enthalpy runs above JANAF's, by 0.5% at 2000 K and 0.9% at 3000 K. For O and OH, older tables' $\bar h$ differs from these by a nearly constant amount, a few hundred kJ/kmol at most, which cancels in $\bar h - \bar h^\circ$.

Where the sources overlap they agree closely:

- Liquids that NASA or NIST and CoolProp both cover: enthalpies of formation within 0.5 kJ/mol and entropies within 3 J/(mol·K).
- Gases that NASA and NIST both cover: enthalpies of formation within 1.4 kJ/mol.
- NASA's notes give heats of combustion for JP-4, JP-5, JP-7 and RP-1; the table's heating values match them within 0.05%.

The exceptions:

- NASA's gas values for propanal and propylene oxide are 2.7 and 1.0 kJ/mol from NIST's. The table uses NIST's measurements for both phases, so each substance's gas and liquid rows agree with each other.
- Propylene glycol's CoolProp model puts its liquid 5 kJ/mol from NIST's value. The table uses NIST's.
- NIST's one liquid value for diethyl ether is 8.5 kJ/mol off its gas value less the enthalpy of vaporization. The table uses the gas value and CoolProp.

A fuel's enthalpy of vaporization comes from CoolProp where CoolProp models it, and otherwise from the difference of its gas and liquid enthalpies of formation, so it carries the uncertainty of both (a few percent).

### Gasoline, diesel and natural gas

Their composition varies, so no database lists them as substances. The tables give them per carbon atom, with the formulas the US EPA uses by default in emissions testing ([40 CFR 1065.655](https://www.ecfr.gov/current/title-40/chapter-I/subchapter-U/part-1065/subpart-G/section-1065.655), Table 2): gasoline CH1.85, diesel No. 1 CH1.93, diesel No. 2 CH1.80, natural gas CH3.78O0.016. Their higher heating values are published ones, and their enthalpies of formation follow from those:

- **Gasoline and diesel No. 2**: GREET 1.8d.1 (Argonne National Laboratory), conventional gasoline and low-sulfur diesel, as tabulated in ORNL's *Biomass Energy Data Book* (2011), Appendix A. Densities from the same table, at 60 °F.
- **Diesel No. 1**: the EPA greenhouse-gas reporting rule, 40 CFR 98: heating value per gallon from Table C-1 and density from Table MM-1. Its density there is the same as kerosene's.
- **Natural gas**: 40 CFR 98, Table C-1, U.S. weighted average: 53.06 kg of CO2 per million Btu, which sets the heat released per carbon atom.

The lower heating values follow from the formulas, with water vapor at 25 °C, like the rest of the table. GREET's own lower heating values are defined a little differently and are up to 0.4% lower. Values for natural gas are per kg of CH3.78O0.016. They leave out the nitrogen a real gas carries, so the table's 54.4 MJ/kg is higher than the 52.2 MJ/kg GREET gives per kg of gas. The sources' compositions and heating values don't quite match each other, so treat the blends' enthalpies of formation as good to 1–2% of the heating value. Natural gas's (−58,600 kJ per kmol of carbon) comes out above methane's for that reason.

These blends have no enthalpy of vaporization or specific heat in the tables. Heavy diesel (No. 4) and residual fuel oils are left out: EPA has no default composition for them (40 CFR 1065.655 requires measuring it), and their sulfur content keeps their carbon content from giving one.

> [!note] Ideal-gas isomers
>
> `kilojoule.idealgas` names gases through the substance registry ([substances.md](substances.md)). A formula several isomers share is taken as its default, the one a combustion problem means (`Properties("C2H2")` is acetylene and `Properties("C3H6")` propylene), with an `AmbiguousSubstanceWarning` that names the others. Write the name (`"cyclopropane"`) for another isomer. Until 2026-12-18, idealgas used PYroMat's species, which are named by formula alone: its C2H2 was vinylidene, C3H6 cyclopropane and C5H12 neopentane.

## Rebuilding the tables

The tables are generated files. To change them, edit `tools/build_combustion_tables.py` and run it, rather than editing the CSVs:

```bash
uv run tools/build_combustion_tables.py
```

It downloads `thermo.inp` from NASA CEA at a fixed commit (or reads a local copy given with `--thermo`), and writes to `kilojoule/tables/combustion_data/`:

- `formation.csv` and `fuels.csv`
- `ideal_gas/`, a table per gas and `air.csv`
- `Kp.csv`

It logs how far apart its sources are wherever they overlap, and how closely straight lines between rows follow the fits. Each substance in its `SUBSTANCES` list names the source of each phase; the first of several isomers listed is the default for their formula. The ideal-gas tables cover the gases in `PRODUCT_GASES` and the fuels that are gases at 25 °C.
