# Combustion tables

kiloJoule includes two property tables for combustion problems, built from public data:

- **formation**: enthalpy of formation, Gibbs function of formation, absolute entropy and molar mass at 25 °C and 1 bar, for 39 fuels, oxidizers and products.
- **fuels**: molar mass, density, enthalpy of vaporization, specific heat, and higher and lower heating values of 20 fuels.

```python
from kilojoule.tables import combustion

A26 = combustion.Table("formation")
A27 = combustion.Table("fuels")

A26.ho_f_molar("CO2")        # -393,508 kJ/kmol
A26.ho_f_molar("H2O", "l")   # liquid water: give the phase
A26.so_molar("Methane")      # by name works too
A27.HHV("CH4")               # 55,513 kJ/kg
A27.M("C8H18")               # 114.23 kg/kmol
```

The columns have the same names as the textbook's Tables A-26 and A-27 (Çengel and Boles), so a notebook that opens those with `Cengel.Table("A26")` works with `combustion.Table("formation")` instead, and needs no copy of the textbook's data.

## Lookups

Each column is a lookup method. Give the row by any of its text columns (name, formula or phase), or by keyword:

```python
A26.ho_f_molar("C8H18", "l")
A26.ho_f_molar(formula="C8H18", phase="l")
```

- A formula that has both a gas and a liquid row returns both unless you give the phase: H₂O, isopentane, n-hexane, n-heptane, n-octane, n-decane, toluene, and methyl and ethyl alcohol.
- An argument that matches no row raises `ValueError`. For example, `A26.ho_f_molar("C12H26", "l")` raises because n-dodecane is listed as a gas only. This applies to `Cengel.Table` too.
- A value a fuel doesn't have, such as the density of a gas, is NaN.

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
| `formula` |            | chemical formula, e.g. `CH4O` for methanol                                             |
| `M`       | kg/kmol    | molar mass                                                                             |
| `density` | kg/L       | at 1 atm and 20 °C (propane and butane: saturated liquid at 20 °C)                    |
| `h_fg`    | kJ/kg      | enthalpy of vaporization: at 25 °C for liquids, at 1 atm and the boiling point for gases |
| `c_p`     | kJ/(kg·K)  | specific heat at 20 °C; ideal-gas value for gases                                      |
| `HHV`     | kJ/kg      | higher heating value at 25 °C (liquid water in the products)                           |
| `LHV`     | kJ/kg      | lower heating value at 25 °C (water vapor in the products)                             |

## Sources

- **Gases and graphite**: the NASA Glenn thermodynamic database (B. J. McBride, M. J. Zehe and S. Gordon, *NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual Species*, NASA/TP-2002-211556), from the `thermo.inp` file distributed with [NASA CEA](https://github.com/nasa/cea) under the Apache License 2.0.
- **Liquids**: NASA's liquid-phase data where it covers 25 °C (water, methanol, ethanol, benzene, toluene, n-hexane, n-heptane, n-octane). Liquid propane, butane and isopentane use NASA's gas values plus the residual enthalpy and entropy of the liquid from [CoolProp](http://www.coolprop.org)'s reference equation of state.
- **n-Decane and n-dodecane**, which the NASA database lacks: measured values from the [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/) (enthalpies of formation by Prosen and Rossini, 1945; entropies from Finke, Gross, et al., 1954).
- **Densities, specific heats of liquids, and enthalpies of vaporization**: CoolProp.
- **Heating values**: computed from the formation table.

The values are for a **1 bar** standard state, like the NASA and NIST data. A table that uses 1 atm gives each gas an absolute entropy 0.11 kJ/(kmol·K) lower, $R_u \ln(1.01325)$; enthalpies don't change. Older tables built from 1970s JANAF and API data differ by a few hundred kJ/kmol for most species, and by up to about 2,200 kJ/kmol for a few whose data has since been revised, such as OH and acetylene.

Where NASA, NIST and CoolProp cover the same liquid, their enthalpies of formation agree within 0.15 kJ/mol (0.4 for n-dodecane) and their entropies within 1.4 J/(mol·K) (3 for n-dodecane).

> [!warning] Ideal-gas isomers
> `kilojoule.idealgas` uses PYroMat, which names species by formula alone. For some formulas PYroMat's species is not the one a combustion problem means: `Properties("C2H2")` is vinylidene, not acetylene, and `Properties("C3H6")` is cyclopropane, not propylene. `C4H8`, `C5H10` and `C6H12` are the cycloalkanes, and `C5H12` is neopentane. Take enthalpies of formation for these from the formation table, which names each isomer.

## Rebuilding the tables

The tables are generated files. To change them, edit `tools/build_combustion_tables.py` and run it, rather than editing the CSVs:

```bash
uv run tools/build_combustion_tables.py
```

It downloads `thermo.inp` from NASA CEA at a fixed commit (or reads a local copy given with `--thermo`), writes `kilojoule/tables/combustion_data/formation.csv` and `fuels.csv`, and logs how far apart its sources are wherever they overlap.
