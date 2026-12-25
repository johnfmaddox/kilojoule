# Heat-transfer properties

kiloJoule gives the properties heat-transfer problems need from public sources, and names the source of every value:

- **Fluids**: `kilojoule.realfluid` evaluates CoolProp's equations of state for about 120 fluids (air, water, nitrogen, refrigerants, …). It also opens liquids CoolProp doesn't have: ethylene glycol, glycerin, mercury and two engine oils. Where CoolProp has no viscosity or conductivity model for a gas, such as carbon monoxide, NASA's fits for the dilute gas fill in.
- **Solids**: `kilojoule.solid` gives thermal conductivity, specific heat, density and thermal diffusivity of 103 materials: pure metals, engineering alloys (stainless steels, aluminum alloys, nickel steels, Inconel, Invar, titanium alloys, brass, beryllium copper, a dilute beryllium alloy), ceramics, glasses, polymers, G-10CR, and insulation and building materials. For 18 of them it also gives the emissivity of an ideal surface.

They replace `kilojoule.tables.Bergman`, which read copies of the textbook's tables (see "Moving from `Bergman.Properties`" below).

```python
from kilojoule import realfluid, solid
from kilojoule.units import Quantity

T = Quantity(80, "degC")
oil = realfluid.Properties("SAE 40 engine oil")
oil.rho(T), oil.mu(T), oil.nu(T), oil.k(T), oil.c_p(T), oil.Pr(T)

cu = solid.Properties("copper")
cu.k(T), cu.c_p(T), cu.rho(), cu.alpha(T), cu.emissivity(T)

print(oil.source)   # where each property comes from
```

The `ht` template imports `realfluid`, `idealgas` and `solid`.

## Liquids

`kj.realfluid.Properties` opens these liquids by name, whatever the case and punctuation (`"Ethylene Glycol"`, `"ethylene_glycol"`), or by a synonym:

| Name                  | Also accepted                                    | Temperatures     |
| --------------------- | ------------------------------------------------ | ---------------- |
| `"SAE 30 engine oil"` | `"SAE 30"`, `"SAE 30 oil"`, `"SAE 30 motor oil"` | 0 °C to 121 °C   |
| `"SAE 40 engine oil"` | `"SAE 40"`, `"SAE 40 oil"`, `"SAE 40 motor oil"` | 0 °C to 121 °C   |
| `"ethylene glycol"`   | `"ethane-1,2-diol"`, `"ethanediol"`, `"C2H6O2"`  | −8 °C to 177 °C  |
| `"glycerin"`          | `"glycerol"`, `"glycerine"`, `"C3H8O3"`          | 20 °C to 100 °C  |
| `"mercury"`           | `"Hg"`, `"liquid mercury"`                       | −20 °C to 300 °C |

`kj.realfluid.liquids()` lists the names. A formula has to be written exactly: `"Hg"` is mercury, `"hg"` isn't.

A bare `"engine oil"` (or `"motor oil"`, `"oil"`) is an error that names both grades: engine oils differ, and SAE 40 is about 1.5 times as viscous as SAE 30. Both are unused mineral oils, specified by their density at 15 °C and kinematic viscosities at 40 °C and 100 °C.

Each liquid has the same methods, at a temperature. Each is named in full, with a short name (see [Property names](property-names.md)):

| Short name | Full name                                  | Property                                                                       |
| ---------- | ------------------------------------------ | ------------------------------------------------------------------------------ |
| `rho`, `v` | `density`, `specific_volume`               | density and specific volume                                                    |
| `c_p`      | `isobaric_specific_heat`                   | specific heat                                                                  |
| `k`        | `thermal_conductivity`                     | thermal conductivity                                                           |
| `mu`, `nu` | `dynamic_viscosity`, `kinematic_viscosity` | dynamic and kinematic viscosity                                                |
| `alpha`    | `thermal_diffusivity`                      | thermal diffusivity, $k/(\rho c_p)$                                            |
| `Pr`       | `prandtl_number`                           | Prandtl number, $\mu c_p/k$                                                    |
| `beta`     | `isobaric_expansion_coefficient`           | volumetric thermal expansion coefficient, $-(1/\rho)(\partial\rho/\partial T)$ |

A plain number is taken in the unit system's temperature unit. Arrays work: an array for one argument and single values for the others give the property at each element, the others held. Arrays given together broadcast as NumPy's do, so a 2 × 1 array of temperatures and 3 pressures give 2 × 3 values. A list of quantities, `T=[qty(300, "K"), qty(80, "degC")]`, is an array of them. This holds for every property module, `realfluid`, `idealgas`, `humidair` and `solid`, and for formulas.

The liquids are taken as incompressible: a pressure is accepted (`oil.rho(T=T, p=p)`) and ignored. A temperature outside a property's source raises `ValueError`, which names the range and the source. `T_min` and `T_max` give the range over which all its properties are known. Glycerin's starts at 20 °C because its specific-heat data does.

> [!note] Gases in realfluid
> realfluid's gases need a pressure as well as a temperature: `air.k(T=T, p=p)`. In every kiloJoule module `k` is the thermal conductivity and `gamma` the ratio of specific heats.

## Surface tension

Boiling and condensation formulas (Rohsenow's nucleate boiling, the critical heat flux, the Bond number) take the surface tension of the liquid against its vapor. realfluid gives it on the saturation line, from CoolProp's correlations (Mulero et al. 2012):

```python
water = kj.realfluid.Properties("Water")
sigma = water.sigma(T=T_sat, x=0)        # or water.surface_tension(p=p, x=0)
sigma = water.sigma(p=Quantity(1, "atm"))  # T or p alone: the saturated liquid
```

Any quality gives the same value, since the liquid and the vapor share the interface. A temperature and a pressure together are off the saturation line, and raise an error saying so. kiloJoule's own liquids and CoolProp's incompressible ones have no surface tension; a problem with one gives it.

## Gases CoolProp has no transport model for

CoolProp has no viscosity or thermal conductivity model for some of its gases. For these, `kilojoule.realfluid` uses NASA's fits for the dilute gas (Svehla, NASA TM-4647, 1995, as distributed with NASA CEA):

- **Viscosity and conductivity:** carbon monoxide, carbonyl sulfide, chlorine, deuterium, fluorine, hydrogen chloride, neon, nitrous oxide, sulfur dioxide, R21 and R40.
- **Conductivity only:** hydrogen sulfide and krypton.

Density, specific heat and every other property still come from CoolProp's equation of state, so `nu`, `alpha` and `Pr` combine the two.

```python
co = kj.realfluid.Properties("CarbonMonoxide")
co.mu(T=Quantity(300, "K"), p=Quantity(1, "atm"))   # 1.79e-5 Pa s
print(co.source)                                     # names the NASA fit for mu and k
```

The fits give the low-density limit, so realfluid uses them only for a gas at no more than 5% of its critical density. For carbon monoxide that is 15.2 kg/m³, about 13 bar at room temperature. Up to that density, the viscosity of nitrogen, oxygen, argon and methane at room temperature stays within about 1% of the low-density value, and the conductivity within about 2%. A denser state, a liquid or a two-phase mixture raises `MissingPropertyError`, and a temperature outside the fit's range (200 K to 15 000 K for carbon monoxide) raises `ValueError`.

NASA states no uncertainty for the fits. Where CoolProp has a reference model to compare with, at 1 atm:

- Fits for simple gases (N₂, O₂, Ar, He, H₂, CH₄, Xe, CO₂) agree with it within about 1% for viscosity and 3% for conductivity.
- Fits for polar and many-atom gases agree within 7% for viscosity and, at worst, 23% for conductivity (R23).

`uv run tools/build_gas_transport.py --check` prints the comparison.

## Solids

`kj.solid.Properties` opens a material by name, whatever the case, spaces and punctuation (`"copper"`, `"aluminum oxide"`, `"alumina"`, `"SS 304"`, `"6061-T6"`), or by its symbol or formula, written exactly (`"Cu"`, `"Al2O3"`):

- **Metals**: aluminum, copper, gold, iron, Armco iron, platinum, silver, tungsten, beryllium, cadmium, chromium, lead, magnesium, molybdenum, nickel, niobium, tantalum, tin, titanium, zinc, zirconium.
- **Alloys**: stainless steels 304, 316 and 347; aluminum 2219-T852, 6061-T6 and 7075-T6; Inconel X-750; Ti-5Al-2.5Sn; dilute beryllium alloy (98% Be).
- **Alloys for low temperatures** (4 K to 300 K or so): aluminum 1100, 3003-F, 5083 and 6063-T5; stainless steel 310 and `"stainless steel 316, cryogenic"`; 2.25%, 3.25%, 5% and 9% nickel steels; Inconel 718; Invar; Ti-6Al-4V; Ti-15V-3Cr-3Sn-3Al (Ti 15-3-3-3); cartridge brass; beryllium copper.
- **Ceramics**: aluminum oxide, beryllium oxide, magnesium oxide, titanium dioxide, thorium dioxide, quartz (parallel and perpendicular to the c-axis), polycrystalline silica (emissivity only), diamond (types I, IIa and IIb).
- **Glasses**: fused quartz, Corning 7740 glass, Pyroceram 9606.
- **Polymers** (4 K to 300 K or so): nylon, Kapton, Teflon, polyethylene terephthalate (PET, Mylar). Near room temperature: acrylic (PMMA), polyethylene, epoxy, silicone rubber, natural rubber.
- **Composites** (4 K to 300 K or so): G-10CR, normal direction and warp direction.
- **Insulation and building materials** (near room temperature): see "Insulation and building materials" below.

`kj.solid.materials()` lists the names, and `kj.solid.materials("metal")` (or `"alloy"`, `"ceramic"`, `"glass"`, `"polymer"`, `"composite"`, `"insulation"`, `"building"`) one group. A bare `"stainless steel"`, `"nickel steel"`, `"G-10"` or `"silica"` is an error that names the choices. The methods are `k(T)`, `c_p(T)`, `rho()`, `alpha(T)` and `emissivity(T)`, or in full `thermal_conductivity`, `isobaric_specific_heat`, `density`, `thermal_diffusivity` and `total_hemispherical_emissivity`.

- Thermal conductivity, and the alloys' specific heat, are interpolated in straight lines between the rows of the source's table. Some of those rows are values the source extrapolated or estimated, or (the alloys' specific heats at low temperatures) calculated from the Kopp-Neumann law, and `.source` says where.
- The alloys' tables run from 0.1 K or 1 K to the melting range, except stainless steel 316's fits, which hold from 300 K to 1700 K. Aluminum alloys lose their temper when heated, and their conductivity then rises; the tables are for the temper named.
- The low-temperature materials use NIST's curve fits, $\log_{10} y = a + b x + \dots + i x^8$ with $x = \log_{10}(T/\mathrm{K})$, over the range each fit is given for. For 316 there are two materials: `"stainless steel 316, cryogenic"` (NIST, up to 300 K) and `"stainless steel 316"` (Argonne, from 300 K). They differ by 9% in $k$ at 300 K, so use one of them throughout a problem. Where NIST splits a property into two fits that don't meet cleanly (310's specific heat jumps 13% at 47 K), `.source` says so.
- Density is the same at every temperature, as in textbook tables: thermal expansion is neglected.
- Emissivity is the total hemispherical emissivity of an *ideal* surface (clean, optically smooth, the bulk material), as NASA CR-71699 recommends it, between the rows of its tables. It is known for aluminum, beryllium, chromium, copper, iron (and Armco iron), nickel, niobium, tin, titanium, aluminum 6061-T6 and 7075-T6, stainless steel 347, Inconel X-750, aluminum oxide, beryllium oxide, magnesium oxide and polycrystalline silica. `.source` gives the report's uncertainty (±0.01 to ±0.04) and the temperatures where its curve is less certain; the curves for chromium, tin, titanium, 7075-T6, 347 and Inconel are less certain throughout. For the oxides the values are normal total emissivities, which the report treats as hemispherical, and beryllium oxide's is a typical value for white specimens rather than a recommendation.

> [!warning] Real surfaces
> An oxidized, rough, blasted or dirty surface emits far more than an ideal one: the report lists 0.40 for oxidized aluminum from 589 K to 811 K, where a clean surface gives 0.06 to 0.07, and 0.88 to 0.92 for oxidized 347 stainless steel from 589 K, where a clean surface gives 0.21 to 0.26 (up to 900 K). Use the ideal value only for a surface that is clean and polished.

- Gold, platinum, thorium dioxide and the diamonds have no public specific heat in kiloJoule yet, and the glasses no specific heat or density. Polycrystalline silica has only an emissivity, and most materials have no emissivity. Of the low-temperature materials only `"stainless steel 316, cryogenic"` has a density yet, and Ti-6Al-4V, Ti 15-3-3-3, Inconel 718, aluminum 1100 and 6063-T5, brass, beryllium copper and PET have no specific heat; Invar's runs only from 4 K to 27 K, and the nickel steels' from 55 K. Asking for one raises `MissingPropertyError`, which names what is missing.

Carbon steels, most brasses and bronzes, the foams and woods of NIST's cryogenic fits, specific heats of insulation and building materials, and the emissivities of real (oxidized, rough, painted) surfaces aren't in kiloJoule yet.

### Insulation and building materials

These come from NIST Standard Reference Database 81, the guarded-hot-plate measurements NBS and NIST made from 1932 to 1983, most of them near 24 °C. Each material is one kind of product over one range of density:

- **Insulation** (`"insulation"`): glass fiber batt, glass fiber board, mineral wool batt, mineral wool (loose fill), expanded polystyrene (EPS), extruded polystyrene (XPS), polyurethane foam, cellular glass, corkboard, perlite (loose fill), vermiculite (loose fill), cellulose (loose fill), silica aerogel, ceramic fiber board, diatomaceous earth (powder), urea-formaldehyde foam, sponge rubber, insulating fiberboard.
- **Building materials** (`"building"`): plywood, gypsum board (drywall), gypsum plaster with perlite or sand aggregate, concrete with sand and gravel, expanded shale, perlite or vermiculite aggregate, concrete block, clay tile brick, Ottawa sand, asphalt, white pine, mahogany.
- **Plastics and rubber** (`"polymer"`): acrylic, polyethylene, epoxy, silicone rubber, natural rubber.

A name with a comma is written in full, as `kj.solid.materials()` lists it: `kj.solid.Properties("concrete, sand and gravel aggregate")`. Common names work too (`"drywall"`, `"EPS"`, `"XPS"`, `"cork"`, `"PMMA"`). A bare `"concrete"`, `"wood"`, `"rubber"`, `"fiberglass"`, `"mineral wool"`, `"polystyrene"`, `"gypsum"` or `"plaster"` is an error that names the choices.

```python
cork = kj.solid.Properties("corkboard")
cork.k(Quantity(24, "degC")), cork.rho()   # 0.0407 W/(m K), 117 kg/m^3
print(cork.source)                         # the database's records behind k, and their scatter
```

- **k** is a straight line through the material's measurements where they span 20 K or more, and their mean otherwise. A few materials are held at their mean over a wider span: those whose specimens differ more than their temperatures do (insulating fiberboard, loose-fill perlite, perlite and vermiculite concretes, perlite plaster, concrete block), and those with only two measurements. `.source` says which, and gives the record numbers, the specimens' densities and the measurements' scatter about the fit (±1% to ±14%).
- **Temperatures**: k holds only over the temperatures measured, typically about 0 °C to 55 °C, and outside them raises `ValueError`. A material measured at one temperature, or within 10 K, is given 5 K either side of the middle. Gypsum board, for instance, was measured at 19 °C and 20 °C, so it is known from 14.4 °C to 24.4 °C, and 25 °C raises an error.
- **Density** is the mean bulk density of the specimens behind k.
- **No specific heat**: the database has none, so `c_p` and `alpha` raise `MissingPropertyError`.

> [!warning] Real products vary
> Conductivity depends on density, moisture and age more than one fit shows. The foams were measured in the 1960s and 1970s, when polyurethane and extruded polystyrene were blown with fluorocarbon gases. Today's boards use other gases, and an aged foam conducts more as air diffuses into its cells. For a product in hand, use the manufacturer's rated value.

NIST holds copyright in SRD 81 under the Standard Reference Data Act. kiloJoule doesn't ship the database: `tools/fetch_nist_srd81.py` downloads it and keeps only the records each material uses, in `tools/solid_sources/nist_srd81_selected.csv`, which `tools/build_solid_tables.py` fits.

## Sources

Every value comes from a source anyone can check, and each object says which:

```python
hg = kj.realfluid.Properties("mercury")
print(hg.source)          # one line per property: source, equation, range, uncertainty
hg.references             # the sources, as Reference objects
hg.references[0].doi

from kilojoule import references
references.cite("Assael2012")                   # the full citation
references.cite("Assael2012", style="bibtex")   # for a LaTeX report
references.all_references()                     # every source kiloJoule uses
```

| Data                                     | Source                                                                                                                                                       |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Solids: thermal conductivity             | NSRDS-NBS 8 (1966) and NSRDS-NBS 16 (1968), National Bureau of Standards                                                                                     |
| Solids: specific heat                    | NASA Glenn coefficients (NASA/TP-2002-211556, via NASA CEA), checked against the NIST-JANAF tables                                                         |
| Solids: density                          | X-ray densities from NBS Circular 539 (1953–55), and PubChem                                                                                                 |
| Alloys, and beryllium                    | NASA CR-71699 (Touloukian, 1966), recommended tables of conductivity, specific heat and density; for stainless steel 316, Argonne report ANL-75-55 (Kim, 1975) |
| Solids: emissivity                       | NASA CR-71699 (Touloukian, 1966), Chapter III (DeWitt, Chua and Parrott), recommended total emissivities of ideal surfaces |
| Solids at low temperatures               | NIST Cryogenic Technologies Group, Material Properties database (trc.nist.gov/cryogenics/materials), curve fits of conductivity and specific heat |
| Insulation and building materials        | NIST Standard Reference Database 81, Heat Transmission Properties of Insulating and Building Materials (Zarr et al.), guarded-hot-plate measurements of conductivity and density |
| Mercury                                  | Holman and ten Seldam (1994) for density, Assael et al. (2012) for viscosity, NSRDS-NBS 8 for conductivity, NASA Glenn for specific heat                     |
| Ethylene glycol                          | Mebelli et al. (2021) for density, viscosity and conductivity; Zábranský et al. (2001) for specific heat                                                     |
| Glycerin                                 | Volk and Kähler (2018) for density, Cheng (2008) for viscosity, Berger Bioucas et al. (2024) for conductivity, Zábranský et al. (2001) for specific heat |
| Gases CoolProp has no transport model for | NASA TM-4647 (Svehla, 1995), dilute-gas fits of viscosity and conductivity, as distributed with NASA CEA (`trans.inp`) |
| Engine oils                              | NBS Circular 154 (1925) and NBS Miscellaneous Publication 97 (1929) for density, specific heat and conductivity; the Walther equation (ASTM D341) for viscosity, through the oils' specifications (Chybowski 2023) |

The government reports are public domain or released for unlimited public use, and the journal papers are open access or hosted by a government laboratory, except Cheng (2008), whose equation is also written out in Volk and Kähler's open code. ASTM D341 is a standard sold by ASTM; kiloJoule uses only the form of its equation.

To add a correlation to kiloJoule, follow the steps in the `kilojoule.references` docstring: one `Reference` per source in `kilojoule/_bibliography.py`, one `Correlation` per property, and tests against values the source prints.

## Moving from `Bergman.Properties`

kiloJoule no longer ships the tables of Bergman, Lavine, Incropera and DeWitt, which are under copyright. `kilojoule.tables.Bergman` is deprecated: importing it warns with `KilojouleDeprecationWarning`, and `Bergman.Properties` opens the replacement of each table, with the same lookups by temperature and a warning that names it:

| `Bergman.Properties`  | Opens instead                                                   |
| --------------------- | --------------------------------------------------------------- |
| `"air"`               | `kj.realfluid.Properties("Air")` at 1 atm                          |
| `"N2"`, `"O2"`        | `"Nitrogen"`, `"Oxygen"` at 1 atm                               |
| `"H2"`, `"He"`        | `"Hydrogen"`, `"Helium"` at 1 atm                               |
| `"co"`, `"co2"`       | `"CarbonMonoxide"`, `"CarbonDioxide"` at 1 atm                  |
| `"ammonia"`           | `"Ammonia"` at 1 atm                                            |
| `"Steam"`             | `"Water"` at 1 atm                                              |
| `"r134a"`, `"r22"`    | `"R134a"`, `"R22"`, saturated liquid                            |
| `"engine_oil_unused"` | `kj.realfluid.Properties("SAE 40 engine oil")`                     |
| `"ethylene_glycol"`   | `kj.realfluid.Properties("ethylene glycol")`                       |
| `"glycerin"`          | `kj.realfluid.Properties("glycerin")`                              |
| `"mercury"`           | `kj.realfluid.Properties("mercury")`                               |

Any other table raises `MissingDataFileError`. `Bergman.Properties(file=...)` still reads a copy of a table you have, for now.

Carbon monoxide's viscosity and conductivity, which CoolProp lacks, come from NASA's dilute-gas fits (see "Gases CoolProp has no transport model for" above).

To move a notebook, open the replacement directly:

```python
from kilojoule import realfluid

oil = realfluid.Properties("SAE 40 engine oil")   # was Bergman.Properties('engine_oil_unused')
oil.rho(T), oil.k(T), oil.Pr(T)                   # the same lookups
air = realfluid.Properties("Air")                 # was Bergman.Properties('air')
air.conductivity(T=T, p=p), air.Pr(T=T, p=p)      # a gas needs its pressure
```

The `ht` template no longer imports `Bergman`, so a notebook that used it without importing it needs `from kilojoule.tables import Bergman`, or better, the lines above.

The values differ somewhat from the textbook's. Engine oils differ the most, because oils differ from one to another: the textbook's oil is more viscous than either grade kiloJoule has, so Reynolds numbers come out higher and Prandtl numbers lower. Each property also holds only over its source's range of temperature, which can be narrower than the textbook table's.
