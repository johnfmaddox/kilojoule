# Heat-transfer properties

kiloJoule gives the properties heat-transfer problems need from public sources, and names the source of every value:

- **Fluids**: `kilojoule.realfluid` evaluates CoolProp's equations of state for about 120 fluids (air, water, nitrogen, refrigerants, …). It also opens liquids CoolProp doesn't have: ethylene glycol, glycerin, mercury and two engine oils. Where CoolProp has no viscosity or conductivity model for a gas, such as carbon monoxide, NASA's fits for the dilute gas fill in.
- **Solids**: `kilojoule.solid` gives thermal conductivity, specific heat, density and thermal diffusivity of 158 materials: pure metals, engineering alloys (carbon, low-alloy and stainless steels, irons, aluminum, nickel, titanium and copper alloys), ceramics, graphite, ice, glasses, polymers, G-10CR, woods, and insulation and building materials. For 18 of them it also gives the emissivity of an ideal surface, and `solid.Surface` gives the emissivity and solar absorptivity of 62 real ones (paints, coatings, finished and oxidized metals).
- **Diffusion of gases**: `kilojoule.diffusion` gives the diffusion coefficient of 64 pairs of gases, water vapor in air among them, for mass-transfer problems.

They replace `kilojoule.tables.Bergman`, which read copies of the textbook's tables (see "Moving from `Bergman.Properties`" below).

```python
from kilojoule import realfluid, solid
from kilojoule.units import Quantity

T = Quantity(80, "degC")
oil = realfluid.Properties("SAE 40 engine oil")
oil.density(T), oil.dynamic_viscosity(T), oil.kinematic_viscosity(T), oil.thermal_conductivity(T), oil.isobaric_specific_heat(T), oil.prandtl_number(T)

cu = solid.Properties("copper")
cu.thermal_conductivity(T), cu.isobaric_specific_heat(T), cu.density(), cu.thermal_diffusivity(T), cu.total_hemispherical_emissivity(T)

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
| `"sodium"`            | `"Na"`, `"liquid sodium"`                        | 98 °C to 1227 °C |
| `"solar salt"`        | `"nitrate salt"`, `"molten nitrate salt"`        | 300 °C to 600 °C |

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

The liquids are taken as incompressible: a pressure is accepted (`oil.density(temperature=T, pressure=p)`) and ignored. A temperature outside a property's source raises `ValueError`, which names the range and the source. `T_min` and `T_max` give the range over which all its properties are known. Glycerin's starts at 20 °C because its specific-heat data does.

> [!note] Gases in realfluid
>
> realfluid's gases need a pressure as well as a temperature: `air.k(T=T, p=p)`. In every kiloJoule module `k` is the thermal conductivity and `gamma` the ratio of specific heats.

## Surface tension

Boiling and condensation formulas (Rohsenow's nucleate boiling, the critical heat flux, the Bond number) take the surface tension of the liquid against its vapor. realfluid gives it on the saturation line, from CoolProp's correlations (Mulero et al. 2012):

```python
water = kj.realfluid.Properties("Water")
sigma = water.surface_tension(temperature=T_sat, quality=0)        # or water.surface_tension(p=p, x=0)
sigma = water.surface_tension(pressure=Quantity(1, "atm"))  # T or p alone: the saturated liquid
```

Any quality gives the same value, since the liquid and the vapor share the interface. A temperature and a pressure together are off the saturation line, and raise an error saying so. kiloJoule's own liquids and CoolProp's incompressible ones have no surface tension; a problem with one gives it.

## Thermal expansion coefficient

The Grashof and Rayleigh numbers of free convection take the fluid's volumetric thermal expansion coefficient, $\beta = -(1/\rho)(\partial\rho/\partial T)$ at constant pressure. realfluid works it out from CoolProp's equation of state:

```python
air = kj.realfluid.Properties("air")
beta = air.isobaric_expansion_coefficient(temperature=Quantity(50, "degC"), pressure=Quantity(1, "atm"))  # 0.00310 1/K
beta = water.beta(T=Quantity(50, "degC"), x=0)                                                            # 0.000458 1/K
```

A gas at a low pressure is close to an ideal one, whose $\beta$ is $1/T$ (0.00309 1/K at 50 °C). A liquid isn't: $1/T$ would be almost seven times too large for the water above, and water below 4 °C has a negative $\beta$, since it shrinks as it warms. A mixture of liquid and vapor has none, and neither do CoolProp's incompressible liquids; asking for one raises an error saying so.

## Gases CoolProp has no transport model for

CoolProp has no viscosity or thermal conductivity model for some of its gases. For these, `kilojoule.realfluid` uses NASA's fits for the dilute gas (Svehla, NASA TM-4647, 1995, as distributed with NASA CEA):

- **Viscosity and conductivity:** carbon monoxide, carbonyl sulfide, chlorine, deuterium, fluorine, hydrogen chloride, neon, nitrous oxide, sulfur dioxide, R21 and R40.
- **Conductivity only:** hydrogen sulfide and krypton.

Density, specific heat and every other property still come from CoolProp's equation of state, so `nu`, `alpha` and `Pr` combine the two.

```python
co = kj.realfluid.Properties("CarbonMonoxide")
co.dynamic_viscosity(temperature=Quantity(300, "K"), pressure=Quantity(1, "atm"))   # 1.79e-5 Pa s
print(co.source)                                     # names the NASA fit for mu and k
```

The fits give the low-density limit, so realfluid uses them only for a gas at no more than 5% of its critical density. For carbon monoxide that is 15.2 kg/m³, about 13 bar at room temperature. Up to that density, the viscosity of nitrogen, oxygen, argon and methane at room temperature stays within about 1% of the low-density value, and the conductivity within about 2%. A denser state, a liquid or a two-phase mixture raises `MissingPropertyError`, and a temperature outside the fit's range (200 K to 15 000 K for carbon monoxide) raises `ValueError`.

NASA states no uncertainty for the fits. Where CoolProp has a reference model to compare with, at 1 atm:

- Fits for simple gases (N₂, O₂, Ar, He, H₂, CH₄, Xe, CO₂) agree with it within about 1% for viscosity and 3% for conductivity.
- Fits for polar and many-atom gases agree within 7% for viscosity and, at worst, 23% for conductivity (R23).

`uv run tools/build_gas_transport.py --check` prints the comparison.

## Diffusion coefficients of gases

`kj.diffusion.Properties` opens a pair of gases, by any name `kilojoule.substances` knows and in either order (the coefficient of A in B is that of B in A). The second gas is air unless you name another:

```python
vapor = kj.diffusion.Properties("H2O", "air")
vapor.mass_diffusivity(temperature=Quantity(25, "degC"), pressure=Quantity(1, "atm"))   # 2.505e-5 m²/s; also .mass_diffusivity(T=T, p=p)
print(vapor.source)                                        # the correlation, its range and its uncertainty

kj.diffusion.pairs()          # every pair
kj.diffusion.pairs("air")     # the gases it has in air
```

`p` is the total pressure. The coefficients are the recommended correlations of Marrero and Mason's review of the measurements (1972): 64 pairs of He, Ne, Ar, Kr, Xe, H₂, N₂, O₂, air, CO, CO₂, N₂O, H₂O, CH₄, C₃H₈ and SF₆. In air: argon, carbon dioxide, carbon monoxide, helium, hydrogen, methane, sulfur hexafluoride and water vapor.

- They are for gases at low density, where D_AB varies as 1/p: up to several bar for most gases near room temperature.
- They are for an equal mix of the two gases. With other compositions D_AB changes by a few percent at most for most pairs.
- The uncertainty the review gives is 1% to 3% at 300 K for most pairs, and 5% to 10% for water vapor in air.
- A temperature outside a pair's data is an error: 9 °C to 797 °C for water vapor in air. To go a little past it, scale from the nearest value with `kj.formulas.mass_diffusivity_scaling` and say so.

The Schmidt and Lewis numbers follow from `kj.formulas.schmidt_number` and `kj.formulas.lewis_number`. Diffusion coefficients in liquids and solids aren't in the library: give them in the problem, with their source.

## Solids

`kj.solid.Properties` opens a material by name, whatever the case, spaces and punctuation (`"copper"`, `"aluminum oxide"`, `"alumina"`, `"SS 304"`, `"6061-T6"`), or by its symbol or formula, written exactly (`"Cu"`, `"Al2O3"`):

- **Metals**: aluminum, copper, gold, iron, Armco iron, platinum, silver, tungsten, beryllium, cadmium, chromium, lead, magnesium, molybdenum, nickel, niobium, tantalum, tin, titanium, zinc, zirconium. Silicon's conductivity runs from 615 K to 1100 K only.
- **Alloys**: stainless steels 301, 304, 316, 347 and 17-4PH; carbon steels 1010, 1020 (mild steel) and A36, and a high-carbon steel; alloy steels 4130 and 4340; wrought iron and gray cast iron; aluminum 2024-T3, 2024-O, 2219-T852, 5052, 6061-T6 and 7075-T6; magnesium AZ31B; Inconel 600, 625, 718 and X-750; Hastelloy X; Ti-5Al-2.5Sn and Ti-6Al-4V; beryllium copper (C17200); manganese bronze (C86500); dilute beryllium alloy (98% Be).
- **Alloys for low temperatures** (4 K to 300 K or so): aluminum 1100, 3003-F, 5083 and 6063-T5; stainless steel 310; 2.25%, 3.25%, 5% and 9% nickel steels; Invar; Ti-15V-3Cr-3Sn-3Al (Ti 15-3-3-3); cartridge brass; and `"stainless steel 316, cryogenic"`, `"Inconel 718, cryogenic"`, `"Ti-6Al-4V, cryogenic"` and `"beryllium copper, cryogenic"`.
- **Ceramics**: aluminum oxide, beryllium oxide, magnesium oxide, titanium dioxide, thorium dioxide, quartz (parallel and perpendicular to the c-axis), polycrystalline silica (emissivity only), diamond (types I, IIa and IIb), ATJ graphite (with and across the grain), pyrolytic graphite (parallel and perpendicular to its layers), ice.
- **Glasses**: soda-lime (window) glass, fused quartz, Corning 7740 glass, Pyroceram 9606.
- **Polymers** (4 K to 300 K or so): nylon, Kapton, Teflon, polyethylene terephthalate (PET, Mylar). Near room temperature: acrylic (PMMA), solid polystyrene, PVC, polyethylene, epoxy, silicone rubber, natural rubber.
- **Composites** (4 K to 300 K or so): G-10CR, normal direction and warp direction.
- **Insulation and building materials** (near room temperature): see "Insulation and building materials" below.

`kj.solid.materials()` lists the names, and `kj.solid.materials("metal")` (or `"alloy"`, `"ceramic"`, `"glass"`, `"polymer"`, `"composite"`, `"insulation"`, `"building"`) one group. A bare `"steel"`, `"stainless steel"`, `"carbon steel"`, `"graphite"`, `"glass"`, `"G-10"` or `"silica"` is an error that names the choices. The methods are `k(T)`, `c_p(T)`, `rho()`, `alpha(T)` and `emissivity(T)`, or in full `thermal_conductivity`, `isobaric_specific_heat`, `density`, `thermal_diffusivity` and `total_hemispherical_emissivity`.

- Thermal conductivity, and the alloys' specific heat, are interpolated in straight lines between the rows of the source's table. Some of those rows are values the source extrapolated or estimated, or (the alloys' specific heats at low temperatures) calculated from the Kopp-Neumann law, and `.source` says where.
- The alloys' tables run from 0.1 K or 1 K to the melting range, except stainless steel 316's fits, which hold from 300 K to 1700 K. Aluminum alloys lose their temper when heated, and their conductivity then rises; the tables are for the temper named.
- The low-temperature materials use NIST's curve fits, $\log_{10} y = a + b x + \dots + i x^8$ with $x = \log_{10}(T/\mathrm{K})$, over the range each fit is given for. Four alloys have two entries, NIST's named "…, cryogenic" and another source's for higher temperatures: 316 (Argonne, from 300 K), Inconel 718, Ti-6Al-4V and beryllium copper (MIL-HDBK-5J). At 295 K to 300 K the two differ by 9% in $k$ for 316, 17% for Inconel 718 and 3% for Ti-6Al-4V, so use one of them throughout a problem. Where NIST splits a property into two fits that don't meet cleanly (310's specific heat jumps 13% at 47 K), `.source` says so.
- The alloys from MIL-HDBK-5J are read from its curves: from the drawing itself where the PDF has one (`tools/digitize_milhdbk5.py`), and by eye, to about 2%, for Inconel 600, Inconel 625 and Hastelloy X.
- Density is the same at every temperature, as in textbook tables: thermal expansion is neglected.
- Emissivity is the total hemispherical emissivity of an *ideal* surface (clean, optically smooth, the bulk material), as NASA CR-71699 recommends it, between the rows of its tables. It is known for aluminum, beryllium, chromium, copper, iron (and Armco iron), nickel, niobium, tin, titanium, aluminum 6061-T6 and 7075-T6, stainless steel 347, Inconel X-750, aluminum oxide, beryllium oxide, magnesium oxide and polycrystalline silica. `.source` gives the report's uncertainty (±0.01 to ±0.04) and the temperatures where its curve is less certain; the curves for chromium, tin, titanium, 7075-T6, 347 and Inconel are less certain throughout. For the oxides the values are normal total emissivities, which the report treats as hemispherical, and beryllium oxide's is a typical value for white specimens rather than a recommendation.

> [!warning] Real surfaces
>
> An oxidized, rough, blasted or dirty surface emits far more than an ideal one: the report lists 0.40 for oxidized aluminum from 589 K to 811 K, where a clean surface gives 0.06 to 0.07, and 0.88 to 0.92 for oxidized 347 stainless steel from 589 K, where a clean surface gives 0.21 to 0.26 (up to 900 K). Use the ideal value only for a surface that is clean and polished, and `solid.Surface` (below) for a real one.

- Some materials lack a property. Silicon has no conductivity below 615 K, gray cast iron no specific heat or density, wrought iron no density, and Corning 7740 and Pyroceram neither specific heat nor density. Polycrystalline silica has only an emissivity, and most materials have no emissivity. Of the low-temperature materials, aluminum 1100, 3003-F and 6063-T5, stainless steel 310, the nickel steels, Invar, cartridge brass, the four polymers and G-10CR have no density yet; aluminum 1100 and 6063-T5, Ti 15-3-3-3, cartridge brass, PET and the cryogenic entries for Inconel 718, Ti-6Al-4V and beryllium copper have no specific heat; Invar's runs only from 4 K to 27 K, and the nickel steels' from 55 K. Asking for one raises `MissingPropertyError`, which names what is missing.

Most brasses and bronzes, and the foams and woods of NIST's cryogenic fits, aren't in kiloJoule yet.

### Carbon steels and irons

A grade of carbon steel is a range of compositions, and its conductivity varies with them: NIST found up to 20% between steels sold as ASTM A36. kiloJoule works out k for 1010, 1020 (also `"mild steel"`) and A36 from NIST's equation (NCSTAR 1-3E, Eq. 7-15) with one typical composition each, which `.source` lists. The compositions are kiloJoule's assumption, not NIST's. As a check, MIL-HDBK-5J gives 51.9 W/(m·K) for AISI 1025 at 0 °C, and `"mild steel"` gives 52.8.

- The equation leaves out carbon, so it overstates k for high-carbon steel. `"high-carbon steel"` is one specimen measured by NBS (0.83% C), as are wrought iron and gray cast iron, from 100 °C to 500 °C only.
- Specific heat is NIST's equation for iron and low-alloy steels, up to 650 °C, for the carbon steels, 4130, 4340 and wrought iron.

### Stiffness and strength

Twenty-seven metals and alloys and nineteen woods also have a modulus of elasticity and strengths, at room temperature:

```python
steel = kj.solid.Properties("alloy steel 4130")
steel.E()       # modulus of elasticity
steel.G()       # shear modulus
steel.nu()      # Poisson's ratio
steel.S_y()     # yield strength
steel.S_ut()    # ultimate strength
steel.S_us()    # ultimate strength in shear
```

These methods take no temperature. Strength falls as a metal gets hot, and the values don't apply there.

**A metal's strengths are minimums for design**, from MIL-HDBK-5J: nearly all of the material is stronger. Many textbooks give typical values, which are higher, so an answer worked with one differs from an answer worked with the other. The yield strength of 6061-T6 is 241 MPa (35 ksi) here, and about 275 MPa as a typical value.

**A strength belongs to a product form and a heat treatment**, and `steel.source` says which. Aluminum 5052 and 5083 and magnesium AZ31B are annealed, their weakest condition. Alloy steel 4130 is normalized, and 4340 is quenched and tempered to 260 ksi. The values for stainless steel 304 and 316 are the annealed ones. Structural steel A36 has its specified minimum yield strength and no ultimate strength yet.

**Woods** have `E()`, the modulus of rupture `S_r()` (the largest bending stress at failure), the strength in compression along the grain `S_uc()` and the strength in shear along the grain `S_us()`, from the Wood Handbook. They are averages of small clear specimens at 12 % moisture, not minimums. Lumber has knots and is weaker: design values for it come from a building code.

A material without a public source for a property raises an error that says so.

### Real surfaces

`kj.solid.Surface` opens a surface by name, and `kj.solid.surfaces()` lists them, or one group: `"paint"`, `"coating"`, `"metal"`, `"oxidized metal"`, `"building"`.

```python
paint = kj.solid.Surface("Z-93")          # white paint, Z-93
paint.total_normal_emissivity(Quantity(300, "K"))   # 0.92
paint.solar_absorptivity()                # 0.17, also paint.alpha_s()
kj.solid.Surface("oxidized steel").total_normal_emissivity()   # 0.95
```

- The paints, coatings, anodized aluminum and metal finishes are NASA's measurements at 300 K (RP-1121, 1984), and have a solar absorptivity too. Brick, concrete, window glass, wood, paint of any color and rough oxidized steel are rounded values from NBS (NBSIR 85-3223, 1985), and three stably oxidized high-temperature alloys are from NASA (Wade, 1959); these have no solar absorptivity.
- `emissivity` is one value over a range of temperature. For NASA's measurements at 300 K the range, 0 °C to 100 °C, is kiloJoule's choice. Give the temperature and it is checked against the range; leave it out and it isn't.
- It is the total *normal* emissivity, except Wade's, which is hemispherical. A heat balance needs the hemispherical one, which is a few percent lower for paints and other nonmetals and up to about 30% higher for bright metals.
- Two samples of one finish can differ a good deal: RP-1121 lists black anodized aluminum with a solar absorptivity of 0.65 and of 0.86.

### Insulation and building materials

Most of these come from NIST Standard Reference Database 81, the guarded-hot-plate measurements NBS and NIST made from 1932 to 1983, most of them near 24 °C. Each material is one kind of product over one range of density:

- **Insulation** (`"insulation"`): glass fiber batt, glass fiber board, mineral wool batt, mineral wool (loose fill), expanded polystyrene (EPS), extruded polystyrene (XPS), polyurethane foam, cellular glass, corkboard, perlite (loose fill), vermiculite (loose fill), cellulose (loose fill), silica aerogel, ceramic fiber board, diatomaceous earth (powder), urea-formaldehyde foam, sponge rubber, insulating fiberboard. From NBSIR 85-3223: calcium silicate board (Marinite I), flexible polyurethane foam.
- **Building materials** (`"building"`): plywood, gypsum board (drywall), gypsum plaster with perlite or sand aggregate, concrete with sand and gravel, expanded shale, perlite or vermiculite aggregate, concrete block, clay tile brick, Ottawa sand, asphalt, white pine, mahogany. From NBSIR 85-3223: clay brick, Type X gypsum board, hardboard, carpet and pad.
- **Woods** (also `"building"`): red and white oak, sugar and red maple, yellow birch, American beech, white ash, shagbark hickory, black cherry, yellow poplar, Douglas fir, southern pine, ponderosa pine, Sitka and white spruce, balsam fir, western hemlock, western redcedar, redwood.
- **Plastics and rubber** (`"polymer"`): acrylic, polyethylene, epoxy, silicone rubber, natural rubber. From NBSIR 85-3223: PVC and solid polystyrene.

A name with a comma is written in full, as `kj.solid.materials()` lists it: `kj.solid.Properties("concrete, sand and gravel aggregate")`. Common names work too (`"drywall"`, `"EPS"`, `"XPS"`, `"cork"`, `"PMMA"`). A bare `"concrete"`, `"wood"`, `"rubber"`, `"fiberglass"`, `"mineral wool"`, `"polystyrene"`, `"gypsum"` or `"plaster"` is an error that names the choices.

```python
cork = kj.solid.Properties("corkboard")
cork.thermal_conductivity(Quantity(24, "degC")), cork.density()   # 0.0407 W/(m K), 117 kg/m^3
print(cork.source)                         # the database's records behind k, and their scatter
```

- **k** is a straight line through the material's measurements where they span 20 K or more, and their mean otherwise. A few materials are held at their mean over a wider span: those whose specimens differ more than their temperatures do (insulating fiberboard, loose-fill perlite, perlite and vermiculite concretes, perlite plaster, concrete block), and those with only two measurements. `.source` says which, and gives the record numbers, the specimens' densities and the measurements' scatter about the fit (±1% to ±14%).
- **Temperatures**: k holds only over the temperatures measured, typically about 0 °C to 55 °C, and outside them raises `ValueError`. A material measured at one temperature, or within 10 K, is given 5 K either side of the middle. Gypsum board, for instance, was measured at 19 °C and 20 °C, so it is known from 14.4 °C to 24.4 °C, and 25 °C raises an error.
- **Density** is the mean bulk density of the specimens behind k.
- **Specific heat**: the database has none. For 22 of its materials it comes from elsewhere: rounded values from NBSIR 85-3223 (Gross, 1985), some for a similar product; the Wood Handbook's equation at 12% moisture for plywood, white pine and mahogany; and quartz's for Ottawa sand. `.source` says which. The other 15 raise `MissingPropertyError`: corkboard, perlite, vermiculite, cellulose, silica aerogel, diatomaceous earth, urea-formaldehyde foam, sponge rubber, perlite and vermiculite concrete, asphalt, polyethylene, epoxy, silicone rubber and natural rubber.
- **Woods by species** are the Wood Handbook's equations (USDA Forest Products Laboratory, 2021) at 12% moisture, with heat flow across the grain. Along the grain k is about 1.8 times as large.
- **Values given only at room temperature** (NBSIR 85-3223's Table 3, and the woods' k) are used from 0 °C to 50 °C, and its tables that start at 20 °C are held at that value down to 0 °C. Those limits are kiloJoule's choice, and `.source` states them.

> [!warning] Real products vary
>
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
| Solids: specific heat NASA lacks         | USGS Bulletin 2131 (Robie and Hemingway, 1995) for gold, platinum, diamond and thorium dioxide; NIST-JANAF for fused quartz and silicon |
| Solids: density                          | X-ray densities from NBS Circular 539 (1953–55), and PubChem                                                                                                 |
| Alloys, and beryllium                    | NASA CR-71699 (Touloukian, 1966), recommended tables of conductivity, specific heat and density; for stainless steel 316, Argonne report ANL-75-55 (Kim, 1975) |
| More alloys                              | MIL-HDBK-5J (2003), its curves of conductivity and specific heat, and its densities |
| Carbon steels and irons                  | NIST NCSTAR 1-3E (Banovic et al., 2005), equations for conductivity from composition and for specific heat; Shelton (1934) for a high-carbon steel, wrought iron and cast iron |
| Graphite, and ice                        | NSRDS-NBS 16 (1968) and NASA Glenn; CRREL Report 81-10 (Yen, 1981) |
| Real surfaces                            | NASA RP-1121 (Henninger, 1984), NBSIR 85-3223 (Gross, 1985), NASA Memorandum 1-20-59L (Wade, 1959) |
| Woods                                    | Wood Handbook, FPL-GTR-282, ch. 4 (Glass and Zelinka, 2021) |
| Solids: emissivity                       | NASA CR-71699 (Touloukian, 1966), Chapter III (DeWitt, Chua and Parrott), recommended total emissivities of ideal surfaces |
| Solids at low temperatures               | NIST Cryogenic Technologies Group, Material Properties database (trc.nist.gov/cryogenics/materials), curve fits of conductivity and specific heat |
| Insulation and building materials        | NIST Standard Reference Database 81, Heat Transmission Properties of Insulating and Building Materials (Zarr et al.), guarded-hot-plate measurements of conductivity and density; NBSIR 85-3223 (Gross, 1985) for specific heats, and for brick, window glass, boards, PVC and polystyrene |
| Mercury                                  | Holman and ten Seldam (1994) for density, Assael et al. (2012) for viscosity, NSRDS-NBS 8 for conductivity, NASA Glenn for specific heat                     |
| Ethylene glycol                          | Mebelli et al. (2021) for density, viscosity and conductivity; Zábranský et al. (2001) for specific heat                                                     |
| Glycerin                                 | Volk and Kähler (2018) for density, Cheng (2008) for viscosity, Berger Bioucas et al. (2024) for conductivity, Zábranský et al. (2001) for specific heat |
| Gases CoolProp has no transport model for | NASA TM-4647 (Svehla, 1995), dilute-gas fits of viscosity and conductivity, as distributed with NASA CEA (`trans.inp`) |
| Diffusion coefficients of gases          | Marrero and Mason (1972), J. Phys. Chem. Ref. Data 1, recommended correlations; free at NIST |
| Engine oils                              | NBS Circular 154 (1925) and NBS Miscellaneous Publication 97 (1929) for density, specific heat and conductivity; the Walther equation (ASTM D341) for viscosity, through the oils' specifications (Chybowski 2023) |

The government reports are public domain or released for unlimited public use, and the journal papers are open access or hosted by a government laboratory, except Cheng (2008), whose equation is also written out in Volk and Kähler's open code. ASTM D341 is a standard sold by ASTM; kiloJoule uses only the form of its equation.

To add a correlation to kiloJoule, follow the steps in the `kilojoule.references` docstring: one `Reference` per source in `kilojoule/references/_bibliography.py`, one `Correlation` per property, and tests against values the source prints.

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
oil.density(T), oil.thermal_conductivity(T), oil.prandtl_number(T)                   # the same lookups
air = realfluid.Properties("Air")                 # was Bergman.Properties('air')
air.thermal_conductivity(temperature=T, pressure=p), air.prandtl_number(temperature=T, pressure=p)      # a gas needs its pressure
```

The `ht` template no longer imports `Bergman`, so a notebook that used it without importing it needs `from kilojoule.tables import Bergman`, or better, the lines above.

The values differ somewhat from the textbook's. Engine oils differ the most, because oils differ from one to another: the textbook's oil is more viscous than either grade kiloJoule has, so Reynolds numbers come out higher and Prandtl numbers lower. Each property also holds only over its source's range of temperature, which can be narrower than the textbook table's.
