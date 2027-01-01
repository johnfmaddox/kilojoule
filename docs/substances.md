---
title: Substances
status: draft
updated: 2026-12-31
---

# Substances

kiloJoule names each substance once, in a registry that every property module shares (`kilojoule.substances`). The registry joins CoolProp's fluids, NASA's thermodynamic database and the combustion tables' substances. It's built offline by `tools/build_substances.py` and ships as `kilojoule/substance_data/substances.json`.

```python
from kilojoule import substances

substances.get("propylene")         # a name, any case, spaces, hyphens or underscores
substances.get("C3H6")              # a formula: the default isomer, with a warning
substances.get("115-07-1")          # a CAS number
substances.get("QQONPFPTGQHPMA-UHFFFAOYSA-N")   # an InChIKey, or an InChI
substances.search("butene")         # every substance with "butene" in a name
```

## Writing a substance

- **Names** never warn. Common and IUPAC names and their synonyms match whatever their case, and spaces, hyphens and underscores don't count: `"carbon dioxide"`, `"Carbon_Dioxide"` and `"CarbonDioxide"` are the same name. CoolProp's fluid names (`"IsoButane"`, `"R134a"`) and NASA's species names (`"C4H10,isobutane"`) work too.
- **Formulas** are case-sensitive: `"CO"` is carbon monoxide and `"Co"` cobalt. `"co"` is an error that suggests both. A formula can be written in any order or grouping (`"CH3CH2OH"`, `"C2H6O"`), and NASA's structural formulas name their isomer exactly (`"CH3OCH3"` is dimethyl ether). Ions end in their charge: `"O2-"`, `"Ar+"`, `"e-"`.
- **A formula several substances share** gives its default, listed below, with an `AmbiguousSubstanceWarning` that names the others. The warning comes every time, so re-running a cell gives the same output. `kilojoule.params["properties.warn_ambiguous"] = False` turns it off.
- **CAS numbers, InChI and InChIKey** are exact.
- **Not accepted:** SMILES strings. One molecule has many SMILES, so matching them needs a cheminformatics library.

A name that matches nothing is an error that suggests the closest names.

## In the property modules

`kilojoule.idealgas` and `kilojoule.realfluid` take any of these forms. idealgas has every gas the registry has ideal-gas data for: the 1,265 NASA gases with fits, and air. realfluid has the 137 fluids CoolProp has an equation of state for, by any of their names, and still takes CoolProp's mixture and backend strings (`"HEOS::Water[0.5]&Ethanol[0.5]"`, `"INCOMP::MEG-20%"`) as they are.

```python
from kilojoule import idealgas, realfluid

co2 = idealgas.Properties("carbon dioxide")   # or "CO2", "124-38-9", ...
steam = realfluid.Properties("water")          # or "Water", "H2O", "7732-18-5"
co2.specific_enthalpy(temperature=T1)               # kJ/kg, zero as the convention sets (conventions.md)
co2.molar_entropy(temperature=T1, pressure=p1)   # molar forms: h_molar, u_molar, s_molar, cp_molar, ...
co2.ho_f_molar, co2.M     # the substance's constants
co2.source                # "carbon dioxide (CO2), ideal gas, NASA Glenn 2002: ..."
```

Values come from NASA's fits, evaluated by kiloJoule. Each gas has a range, `T_min` to `T_max`, and a temperature outside it is an error. NASA's fits start at 200 K for most common gases, and at 298.15 K for many fuels, refrigerants and radicals. For 49 of those, the ideal-gas part of CoolProp's equation of state gives the values below 298.15 K ([which ones](#gases-below-29815-k)). A substance without ideal-gas data, such as R134a, is an error that points to `realfluid`, and a gas CoolProp lacks, such as OH, an error in `realfluid` that points to `idealgas`. NASA's name of a liquid or solid (`"H2O(L)"`) is an error in `idealgas`, not the gas.

Where h and s are zero is the same for a substance in every module, and set by the convention ([Property conventions](conventions.md)).

### Gases below 298.15 K

NASA's fits for these 49 gases start at 298.15 K, and the ideal-gas part of CoolProp's equation of state gives the values below that, down to the temperature in parentheses, in K:

- **Hydrocarbons:** cis-2-butene (135), trans-2-butene (168), benzene (279), isobutane (114), n-butane (135), 1-butene (200), isobutene (133), cyclohexane (280), cyclopentane (180), cyclopropane (273), ethane (91), ethylbenzene (179), n-heptane (183), n-hexane (178), neopentane (257), n-octane (217), isopentane (113), n-pentane (144), propane (86), propylene (88), propyne (273), toluene (178).
- **Refrigerants and other halogen compounds:** R11 (163), R12 (117), R13 (99), R14 (120), R21 (200), R22 (116), R23 (119), R32 (137), R40 (230), R41 (130), R116 (174), R1123 (260), vinyl chloride (225).
- **Others:** acetone (179), carbonyl sulfide (135), chlorine (173), deuterium (19), dimethyl ether (132), ethanol (160), ethylene oxide (161), fluorine (54), heavy water (277), hydrogen chloride (160), hydrogen sulfide (188), nitrous oxide (183), sulfur dioxide (198), sulfur hexafluoride (224).

Enthalpy and entropy have no step at 298.15 K, and the two specific heats agree within 1 % there. Most gases go down to where CoolProp's equation starts, usually the triple point. 1-Butene, R1123 and vinyl chloride stop sooner, since CoolProp's specific heat for them drifts away from published values at lower temperatures, by 3 to 6 %. The specific heats of the others were compared with published values, or with those that follow from the molecule's vibration frequencies. They agree within 1.5 %, most within 0.5 %, except ethylene oxide, which is 1.9 % above the published value at 273 K (NASA's own value is 1.3 % above it at 298.15 K). Cyclohexane, cyclopropane, deuterium, n-octane and R116 haven't been compared.

## Units of a substance

A mass or mole quantity can carry its substance: `kJ/kg_water` rather than `kJ/kg`. kiloJoule then refuses a calculation that mixes substances where that makes no sense, instead of giving a number.

```python
air = kj.idealgas.Properties("air")
T1 = Quantity(100, "degC")
h_1 = steam.specific_enthalpy(temperature=T1, quality=1)       # 2675.6 kJ/kg_water, shown as kJ/kg_w
h_a = air.specific_enthalpy(temperature=T1)              # 100.92 kJ/kg_a
h_1 + h_a                      # DimensionalityError: different substances
Quantity(2, "kg/s")*h_1        # 5351.1 kJ/s: plain kg takes on water and cancels
```

**Where substance units come from.** Every mass or mole quantity from `realfluid`, `idealgas` and `humidair`, from the combustion tables, and from a substance's constants (`M`, `ho_f_molar`, `HHV`, …) is in its substance's units. You can write them too: a mass or mole unit, an underscore and the substance, in any form this page lists: `kg_water`, `kg_H2O`, `kmol_CO2`, `lbm_R134a`, `pound_mole_water`. `kg_H2O` and `kg_R718` are the same unit as `kg_water`. A substance the registry doesn't know is an error with suggestions, so a typo never creates a new substance. Dry air and air are one substance (`kg_a`, `kg_dry_air` and `kg_air` are one unit).

**Plain kg and kmol take on a substance.**

- In `+` and `−`: 2 kg + 3 kg_water is 5 kg_water.
- In `*` and `/`, a plain unit takes the substance whose unit it would cancel: kg/s × kJ/kg_water is kJ/s, and kg/s × kg_water/kg_a is kg_water/s. If no substance's unit, or two different ones, could be cancelled, it stays plain.
- A plain value can't be checked: `mdot*h_water` passes if `mdot` was written in plain kg/s. Write `Quantity(2, "kg_air/s")` to have kiloJoule check it.

**Amounts of different substances add; values per amount don't.**

- Amounts of different substances add to a plain amount: kg_water + kg_a is kg, N_CO2 + N_H2O + N_N2 is kmol, and m_fuel + m_air is kg, so totals and mass balances need no conversion. The total takes on a substance where one is given, as a plain amount does: in a state's row, in a product (`mdot_total*h_P`), or with `.to("kmol_P")`. It never takes on one in a later sum, so the order of the terms doesn't matter.
- With a mixture per amount in the units, the sum is the mixture's: kg_N2/kmol_a + kg_O2/kmol_a is kg_a/kmol_a, so a mixture's molar mass M = Σ y_i M_i comes out per amount of the mixture. A term whose substance isn't one of the mixture's components is an error that names it. Air (N2, O2, Ar and CO2) and humid air (dry air and water) are mixtures.
- Values per amount of different substances never add: kJ/kg_a + kJ/kg_water raises `DimensionalityError`, with a note on the fix. Weight each by its fraction for a value per amount of the mixture: Σ y_i h̄_i is in kJ/kmol of the mixture.
- A component's fraction cancels next to a quantity with no mass or mole units: with y_O2 in kmol_O2/kmol_a, y_O2·p is in kPa, ready for a property call. Next to a value with substance units it stays, so the wrong pairing y_O2·h̄_H2O fails when summed.
- Comparisons don't mix substances: 1 kg_water == 1 kg_CO2 is False.

> [!warning] Plain numbers are not amounts
>
> `1*h_CO2 + 2*h_H2O` adds kJ/kmol_CO2 to kJ/kmol_water and raises. Write the amounts with their units, `Quantity(1, "kmol")*h_CO2 + Quantity(2, "kmol")*h_H2O`, which gives kJ.

**Conversions.** `.to()` with plain units drops the substance, explicitly: `h_1.to("kJ/kg")`. A substance's mass and amount convert through its molar mass when both units name the substance: `Quantity(1, "kmol_water").to("kg_water")` is 18.015 kg_water. Mass never becomes amount otherwise, so `Quantity(1, "kmol_water").to("kg")` is an error. One substance never converts to another. A property object accepts its own substance's values and plain ones, and refuses another substance's: `steam.temperature(specific_enthalpy=h_a, pressure=p1)` raises.

**Abbreviations.** A substance unit is shown with the substance as a subscript: kg_w for water, kg_a for dry air, kg_ha for humid air, kg_R134a for a refrigerant, and otherwise the formula, with its digits as subscripts (kg_CO₂). The abbreviation belongs to the substance, so every object and value of it shows the same one. Change it in any of these ways:

```python
steam = kj.realfluid.Properties("water", abbreviation="H2O")   # when creating an object
steam.abbreviation = "H2O"                                   # afterwards
kilojoule.units.set_abbreviation("water", "H2O")             # without an object
```

```toml
# kilojoule.toml, in kiloJoule's config folder: applies to every notebook
[abbreviations]
water = "H2O"
```

Setting a different abbreviation for a substance that already has one replaces it everywhere and warns that it did. Plain text (`str()`) keeps the unit as written: `kJ/kg_water`, `kJ/kg_CO2`.

**Tables.** Each state of a `states` table records its substance, in a `substance` column shown first. A column has one unit, and each state's value is held in it in that state's substance: in a column in kJ/kg, water's enthalpy is in kJ/kg_water and air's in kJ/kg_a. So a combined-cycle table holds both, and `specific_enthalpy[2] - specific_enthalpy[1]` across them raises. Headers show the column's unit without its substance (`h [kJ/kg]`); the substance column says which substance each state is. A humid-air table holds a water stream (condensate, spray water) the same way, as a water state among the humid-air states: `kj.states.fix('w', water, T, quality=0)`. A unit that names two substances keeps them, since the ratio needs them to be read (`omega [kg_w/kg_a]`).

A state gets its substance from, in this order:

1. setting it: `states[1, "substance"] = "water"` (a name, formula or property object), which replaces one it had
2. a property lookup stored in the state, `water.specific_enthalpy(…)` or `kj.states.fix(1, water)`
3. otherwise, the first value whose units name one substance (`Quantity(3, "kg_CO2/s")`); a lookup of another substance replaces it

Once a state has a substance:

- its plain values take it on: `mass_flow_rate[1] = Quantity(2, "kg/s")` holds 2 kg_water/s, and so do plain values stored before
- a value of another substance raises `DimensionalityError`, with a note on giving it another state
- a humid-air state also holds dry air's and water's values (kJ/kg_a, kg_w/kg_a), and its plain values stay plain, since a plain kg could be dry air or humid air

## Mixtures of your own

`kj.Mixture` declares a mixture at a fixed composition as a substance of its own:

```python
products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")
gas = kj.idealgas.Properties(products)          # or kj.realfluid.Properties(products)
kj.states.fix('P', gas, T, p)                   # h in kJ/kg_P

gas = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P", model="idealgas")
```

- **Components** are written in any form this page lists, with mole amounts or fractions (normalized), mass amounts with `basis="mass"`, or Quantities in kmol or kg. A component that is a mixture itself, such as `"air"`, adds its own components.
- **The abbreviation is required**, so two mixtures (lean and rich products) can't share a subscript by accident. It's the subscript of the mixture's units, `kg_P` and `kmol_P`, and the registry finds the mixture by it and by its `name=` (the abbreviation, by default). It may be a formula that means something else (P is phosphorus), but not a registry substance's name, an abbreviation already in use (w, a, ha), or one of the mixture's own components.
- **Declaring it again** with the same composition, as a cell that runs again does, gives the same substance. Another composition under the same abbreviation replaces it and warns, since values already in kmol_P now belong to the new composition.
- **Constants**: `products.M` (kg_P/kmol_P), `products.mole_fractions` and `products.mass_fractions` (by substance).
- **The rules above know it**: kg_CO2/kmol_P + kg_N2/kmol_P is kg_P/kmol_P, y_CO2·p with y_CO2 in kmol_CO2/kmol_P is in kPa, and kg_Ar/kmol_P raises, argon not being a component.
- **Zero of h and s**: under every convention but `"legacy"`, h includes the components' enthalpies of formation and s is absolute, so a mixture's values add with other species' in a reacting mixture's energy balance. That's NASA's basis in `idealgas`; `realfluid` adds each component's offset weighted by its mole fraction, so the two agree at low pressure. Under `"legacy"`, each module's own zero.
- **Real-fluid mixtures** go through CoolProp (`HEOS::CarbonDioxide[0.116]&…`). Only pairs with binary interaction parameters work; the combustion gases N2, O2, CO2 and H2O have them. A missing pair, or a component CoolProp doesn't have, is an error that says so when the object is made. Mixture flashes fail more often than a pure fluid's, especially in two phases, and an error then names the inputs and suggests T and p or `idealgas`.

Air and humid air keep their own objects.

### A mixture from a state's species rows

`kj.Mixture(species='P')` reads its composition from state P's species rows in [the states table](tables.md#species) each time it's used, so it follows a reaction's amounts as the notebook works them out:

```python
P = kj.Mixture(species='P')                     # state P's substance, kg_P and kmol_P
amount['P','CO2'] = 1;  amount['P','H2O'] = 2;  amount['P','N2'] = 2*3.76*a_th
gas = kj.idealgas.Properties(P)
kj.states.fix('P', gas)                         # fills y, mf, p_i, …; N stays as given
```

- **The abbreviation** is the state's name, unless `abbreviation=` gives another. The mixture becomes the state's substance, so plain fractions of it take on its units (`mole_fraction['P','CO2']` in kmol_CO2/kmol_P).
- **The composition** comes from the first of `N`, `y`, `m` and `mf` that has rows for the state, normalized. Another of those columns may hold the same species, as fix() fills them; one that names a species the source column doesn't have (with a nonzero value) is an error, since the two can't both hold.
- **Any species** may be added to the state's rows: they define the mixture, rather than being checked against it.
- **The properties follow the rows**: `idealgas` and `realfluid` objects rebuild when the composition changes, and an object made before the rows exist works once they do. Until then, using it raises an error that says to give the rows first.
- **An unknown amount** (`amount['P','N2'] = 3.76*a` with `a` not known yet, in a `%%kilojoule` cell) leaves the mixture's properties unknown: a line that uses them depends on the amount, and the cell carries on. Outside a cell, `kilojoule.mixtures.UnknownComposition` names the unknown amounts.

## What an entry holds

| Attribute | Holds |
| --- | --- |
| `name`, `synonyms`, `formula` | how the substance is written |
| `id` | the InChIKey, or for a substance without one (mixtures, blends, NASA's species no other source has) its name |
| `cas`, `inchi`, `inchikey` | identifiers, from CoolProp or PubChem |
| `kind` | `"pure"`, `"mixture"` (air, humid air, refrigerant blends) or `"blend"` (fuels per carbon atom: gasoline, diesel, Jet-A) |
| `sources` | the key each source uses: `coolprop`, and `nasa` by phase |
| `ideal_gas` | the source `kilojoule.idealgas` uses: `"nasa"`, or `"nasa+coolprop"` for the [49 gases](#gases-below-29815-k) with CoolProp's values below 298.15 K; None without ideal-gas data |
| `M` | molar mass |
| `ho_f_molar`, `go_f_molar`, `so_molar` | enthalpy and Gibbs function of formation and absolute entropy of the gas at 25 °C and 1 bar; `formation("l")` for another phase |
| `HHV`, `LHV` | heating values of fuels |
| `T_critical`, `p_critical` | critical point, for fluids CoolProp models |

## Default isomers

Defaults are the substance an engineering text means: propylene, acetylene, n-butane, n-octane rather than isooctane, ethanol rather than dimethyl ether. Where the combustion tables list a formula, the registry resolves it to the same substance (ethylbenzene for C₈H₁₀, as in the textbook's fuels table). C₅H₁₂ is n-pentane in both, by the straight-chain rule, though the textbook lists isopentane first. A group made up only of NASA's radicals and small molecules, and not listed by hand, defaults to its most stable member, the one with the lowest enthalpy of formation ("most stable" below).

<!-- defaults: written by tools/build_substances.py -->

| Formula | Default | Others | Rule |
| --- | --- | --- | --- |
| AlHO | ALOH | HALO | most stable |
| B2H3 | B2H3 | B2H3,db | most stable |
| B2H4 | B2H4,db | B2H4 | most stable |
| B2H5 | B2H5 | B2H5,db | most stable |
| B3H7 | B3H7,Cs | B3H7,C2v | most stable |
| BHO | HBO | BOH | most stable |
| Br2O | BrOBr | BrBrO | most stable |
| BrO2 | BrOO | OBrO | most stable |
| C2H2 | acetylene | vinylidene | listed |
| C2H2Cl2 | R1130(E) | C2H2CL2 | listed |
| C2H2F2 | R1132a | R1132(E), C2H2F2 | listed |
| C2H4O | ethylene oxide | acetaldehyde | listed |
| C2H6O | ethanol | dimethyl ether | listed |
| C2N | CNC | CCN | most stable |
| C3H2F4 | R1234yf | R1234ze(E), R1234ze(Z) | listed |
| C3H2F6 | R236fa | R236ea | listed |
| C3H3 | C3H3,2-propynl | C3H3,1-propynl | most stable |
| C3H3F5 | R245fa | R245ca | listed |
| C3H4 | propyne | allene, cyclopropene | listed |
| C3H6 | propylene | cyclopropane | listed |
| C3H6O | acetone | propanal, propylene oxide | listed |
| C3H7 | C3H7,i-propyl | C3H7,n-propyl | most stable |
| C3H8O | 1-propanol | 2-propanol | listed |
| C4H10 | n-butane | isobutane | listed |
| C4H10O | 1-butanol | diethyl ether | listed |
| C4H2F6 | R1336mzz(Z) | R1336mzz(E) | listed |
| C4H6 | 1,3-butadiene | 1-butyne, 2-butyne, cyclobutene | listed |
| C4H8 | 1-butene | cis-2-butene, isobutene, trans-2-butene, cyclobutane | listed |
| C4H9 | C4H9,t-butyl | C4H9,n-butyl, C4H9,i-butyl, C4H9,s-butyl | most stable |
| C5H10 | 1-pentene | cyclopentane | listed |
| C5H11 | C5H11,t-pentyl | C5H11,pentyl | most stable |
| C5H12 | n-pentane | isopentane, neopentane | listed |
| C6H12 | 1-hexene | cyclohexane | listed |
| C6H14 | n-hexane | isohexane | listed |
| C7H16 | n-heptane | 2-methylhexane | listed |
| C8H10 | ethylbenzene | m-xylene, o-xylene, p-xylene | listed |
| C8H18 | n-octane | isooctane | listed |
| CH3O | CH2OH | CH3O | most stable |
| CHN | hydrogen cyanide | hydrogen isocyanide | listed |
| CN2 | NCN | CNN | most stable |
| F2S2 | S2F2 | FS2F | most stable |
| FO2 | FO2,FOO | FO2,OFO | most stable |

<!-- end of defaults -->
