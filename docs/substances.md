---
title: Substances
status: draft
updated: 2026-12-18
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

`kilojoule.idealgas` and `kilojoule.realfluid` take any of these forms (since 2026-12-18). idealgas has every gas the registry has ideal-gas data for: the 1,265 NASA gases with fits, and air. realfluid has the 137 fluids CoolProp has an equation of state for, by any of their names, and still takes CoolProp's mixture and backend strings (`"HEOS::Water[0.5]&Ethanol[0.5]"`, `"INCOMP::MEG-20%"`) as they are.

```python
from kilojoule import idealgas, realfluid

co2 = idealgas.Properties("carbon dioxide")   # or "CO2", "124-38-9", ...
steam = realfluid.Properties("water")          # or "Water", "H2O", "7732-18-5"
co2.h(T=T1)               # kJ/kg, zero as the convention sets (conventions.md)
co2.s_molar(T=T1, p=p1)   # molar forms: h_molar, u_molar, s_molar, cp_molar, ...
co2.ho_f_molar, co2.M     # the substance's constants
co2.source                # "carbon dioxide (CO2), ideal gas, NASA Glenn 2002: ..."
```

Values come from NASA's fits, evaluated by kiloJoule. The 148 gases whose NASA fits start at 298.15 K, where PYroMat's start at 200 K (ethane, propane, n-butane, benzene, ...), use PYroMat instead (`ideal_gas` below). A substance without ideal-gas data, such as R134a, is an error that points to `realfluid`, and a gas CoolProp lacks, such as OH, an error in `realfluid` that points to `idealgas`. NASA's name of a liquid or solid (`"H2O(L)"`) is an error in `idealgas`, not the gas.

Where h and s are zero is the same for a substance in every module, and set by the convention ([Property conventions](conventions.md)).

## What an entry holds

| Attribute | Holds |
| --- | --- |
| `name`, `synonyms`, `formula` | how the substance is written |
| `id` | the InChIKey, or for a substance without one (mixtures, blends, NASA's species no other source has) its name |
| `cas`, `inchi`, `inchikey` | identifiers, from CoolProp or PubChem |
| `kind` | `"pure"`, `"mixture"` (air, humid air, refrigerant blends) or `"blend"` (fuels per carbon atom: gasoline, diesel, Jet-A) |
| `sources` | the key each source uses: `coolprop`, `pyromat`, and `nasa` by phase |
| `ideal_gas` | the source `kilojoule.idealgas` uses: `"nasa"`, or `"pyromat"` for the 148 gases whose NASA fits start at 298.15 K and PYroMat's at 200 K; None without ideal-gas data |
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
