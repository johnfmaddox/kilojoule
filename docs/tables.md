---
title: State and process tables
status: draft
updated: 2026-12-30
---

# State and process tables

A notebook keeps its states in one table, `kj.states`, with a row per state and a column per property. `kj.setup()` gives it the columns its preset names, and `from kilojoule.symbols import *` binds each column to its name, so `T`, `p` and `h` are the table's columns. The table is a `QuantityTable` and each column a `Column` (`kilojoule.organization`):

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
water = kj.realfluid.Properties("water")

temperature[1] = Quantity(50, "degC")
pressure[1] = Quantity(100, "kPa")
kj.states.fix(1, water)
```

## Entries

| Write | Gives |
| --- | --- |
| `temperature[1] = …`, `specific_enthalpy['2s'] = …` | sets a state's value; the ID is text, so `temperature[1]` is `temperature['1']` |
| `temperature[1]` | the value (in plain Python, `KeyError` if state 1 has none; in `%%kilojoule`, an unknown) |
| `states[1, 'temperature']` | the same value |
| `1 in T` | whether state 1 has a value for T |
| `temperature[1] = None`, `del temperature[1]` | removes the value |
| `del states[1]` | removes the state from every column |

Each column has one unit, and a value is converted to it as it's stored. A temperature column holds absolute temperatures and shows them in °C or °F. `T.set_units('degF')` changes a column's unit. `kj.states.add_property('Alt', 'ft')` adds a column and returns it.

## States and columns

| Write | Gives |
| --- | --- |
| `for state in states`, `list(states)` | the states' IDs, in order: `1`, `2`, `2s`, `3`, `10` |
| `len(states)`, `'2s' in states` | how many states there are, whether there's a state 2s |
| `states[1]` | state 1 as a dict, with its `ID`; plots take it: `Ts.plot_state(states[1])` |
| `kj.states.columns` | the columns shown, by name: `kj.states.columns['T']` is the T column, and `for name in states.columns` gives their names |
| `for v in h`, `list(h)`, `max(T)` | column h's values, in the table's order of states |
| `h.items()`, `h.states` | `(state, value)` pairs; the IDs of the states h has a value for |

As with a pandas Series, `in` asks about states (`1 in h`) while iterating a column gives its values.

## Ranges

A range takes states by ID, with both ends included, in the table's order:

| Write | Gives |
| --- | --- |
| `states[1:4]` | states 1 to 4 as dicts, `2s` included if the table has it |
| `states['2s':]`, `states[:3]` | from 2s to the last state; from the first to 3 |
| `specific_enthalpy[1:4]` | column h for states 1 to 4: iterate it for the values, or give it to `Summary` and `check_solutions` |

```python
kj.Summary(specific_enthalpy[1:4], n_col=4)            # instead of kj.Summary([f'h[{i}]' for i in range(1, 5)], n_col=4)
kj.check_solutions([temperature[1:4], 'eta_th'])
```

An end the table doesn't have is an error. A range has no step.

## Fixing a state

`kj.states.fix(state, source, *known, **known)` looks up a state's other properties from ones it knows. The arguments come in this order: the state, the property object, then the known properties.

| Write | Uses |
| --- | --- |
| `kj.states.fix(2, water)` | what state 2 already has: the first pair that works, with T and p tried last |
| `kj.states.fix(2, water, p, h)` | the p and h columns' values for state 2 |
| `kj.states.fix(2, water, pressure[2], specific_enthalpy=specific_enthalpy[2])` | values: by their units, or by name where units can't tell (h and u) |
| `kj.states.fix(2)` | the table's `property_source` |

Given properties are stored, and every other column the property object can look up is computed again, replacing what was there. The report shows the state's row and says which properties it used ("from $p_2$ and $h_2$"), and lists any it couldn't find, with the reason: `Not found: p₂, v₂, … (not enough known properties: T)`. A property that isn't defined at the state, such as the quality of a superheated vapor, is left empty without a note.

Another order raises `TypeError` with the call written the right way: `kj.states.fix(12, p, x, water)` says to write `kj.states.fix(12, water, p, x)`.

## Substances

Each state records its substance, in a `substance` column shown first. A property lookup or `fix()` sets it, or you can: `states[1, 'substance'] = 'water'`. A state's values keep its substance (kJ/kg_water), and headers show the column's unit without one (`h [kJ/kg]`). So one table holds states of different substances: in a humid-air table, condensate or spray water is a water state of its own (`kj.states.fix('w', water, T, quality=0)`), in the same `h` and `s` columns as the air. See [Substances](substances.md#units-of-a-substance).

## Species

A state that is a mixture has a row per species under its own: a states column's second index is a species, by name or formula. `N[2]` is state 2's amount and `N[2, 'CO2']` its carbon dioxide's; `%%kilojoule` writes it species first, as the textbook does: $N_{\mathrm{CO_2},2}$.

```python
products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")
kj.states.fix('P', kj.idealgas.Properties(products), T, p)
amount['P'] = Quantity(25.8, 'kmol')
p_CO2 = partial_pressure['P', 'CO2']           # 11.6 kPa
amount['P', 'H2O']                     # 4 kmol_H2O
mole_fraction['P', 'N2']*molar_enthalpy['P', 'N2']   # kJ/kmol_P
```

| Entry | Holds |
| --- | --- |
| `mole_fraction[2, 'CO2']`, `mass_fraction[2, 'CO2']` | mole and mass fractions, in kmol_CO2/kmol_P and kg_CO2/kg_P |
| `amount[2, 'CO2']`, `mass[2, 'CO2']`, `mass_flow_rate[2, 'CO2']` | the species' amount, in kmol_CO2, kg_CO2, kg_CO2/s |
| `molar_mass[2, 'CO2']` | its molar mass |
| `partial_pressure[2, 'CO2']` | its partial pressure, y·p |
| `molar_enthalpy[2, 'CO2']`, `molar_entropy[2, 'CO2']`, `molar_gibbs_energy[2, 'CO2']` | its molar h, s and Gibbs function at the state's T and its partial pressure |

- **`fix()` fills them** for a mixture state (one of `kj.Mixture`, or air): the fractions, molar masses and partial pressures, the amounts from the state's own N, m or mdot, and, with `idealgas`, h̄, s̄ and ḡ on the formation basis whatever the convention, so they add up to the mixture's on that basis. `realfluid` fills the composition only. A value set after `fix()` replaces the one it filled.
- **The rows show once used**: when the notebook sets or reads one of the state's species entries. The air states of a cycle stay one row each.
- **A plain fraction takes on its state's mixture**: `mole_fraction[2, 'N2'] = 0.66` is in kmol_N2/kmol_P once state 2 is P, so y·p is in kPa. A plain amount takes on its species: `amount[2, 'CO2'] = 3` is 3 kmol_CO2. A fraction in a name of its own (`y_N2 = 0.66`) stays plain.
- **A species must be one of the state's components**, once the state has a substance: `mole_fraction[1, 'CO'] = 0.1` for an air state raises, and so does any species entry for a water state. A state whose substance is `kj.Mixture(species=...)` takes any species: its rows define the mixture (see [Substances](substances.md#a-mixture-from-a-states-species-rows)).
- `p_i`, `h_molar`, `s_molar` and `g_molar` are columns of every table, shown once they hold a value; `p_i` has no `Delta_` column.
- `g`, the Gibbs function per unit mass (h − T s), is a column of every table too, shown once it holds a value, with `Delta_g`. `from kilojoule.symbols import *` doesn't bind it, since a notebook's `g` is gravity and re-running the import cell would replace it: it's `kj.specific_gibbs_energy`, and `specific_gibbs_energy[2] = specific_enthalpy[2] - temperature[2]*specific_entropy[2]` in a `%%kilojoule` cell with no `g` of its own binds it. `fix()` fills it once it's shown.
- A name that isn't defined, given a state and a species (`x_i[2, 'CO2'] = 0.3`), becomes a states column, as `cp[3] = 4.18` does; given two states, a processes column. A state named after a substance (`'air'`) makes that ambiguous and is an error that asks for another name.

## Showing a table

`kj.states` on a cell's last line shows the table. `kj.states.display()` shows it from anywhere in a cell, `kj.Summary()` shows it with the notebook's other values, and `kj.states.to_pandas()` gives a DataFrame of numbers. Each column gets one number of decimal places; `kj.states.display(decimals={"T": 1})` or `T.decimals = 1` changes it. `kj.states.display(uncertainty=True)` puts each value's ± after it, and the `display.table_uncertainty` setting does in every table ([In tables](uncertainty.md#in-tables)).

## Processes

A second table, `kj.processes`, holds what happens between states: heat transfer and work, a row per process. `kj.setup("thermo")` and `kj.setup("humid air")` give it the columns `q` and `w` (per unit mass), `Q` and `W`, and `Qdot` and `Wdot`, bound to those names as the state columns are. Other presets show none, but any column appears once it gets a value.

```python
specific_heat_transfer[2, 3] = specific_internal_energy[3] - specific_internal_energy[2]            # process 2→3, shown as q₂→₃
specific_work[1, 2] = specific_internal_energy[1] - specific_internal_energy[2]
power['comp'] = mass_flow_rate[1]*(specific_enthalpy[1] - specific_enthalpy[2])   # a process named for its equipment
```

| Write | Gives |
| --- | --- |
| `specific_heat_transfer[2, 3]`, `specific_heat_transfer['2-3']` | process 2→3's value; its ID is `'2-3'` |
| `power['comp']` | a process named for its equipment |
| `processes[2, 3]` | the process as a dict, with its `ID` |
| `processes[2, 3, 'specific_heat_transfer']`, `processes['comp', 'power']` | one entry |
| `processes[2, 3, 'path'] = 'isentropic'` | how the process goes, for plots |
| `kj.processes.add('comp', 1, 2)` | gives a named process its first and last states |
| `kj.processes.add('mix', [1, 2], 3)` | a process with several inlets or outlets (see below) |
| `(2, 3) in q`, `list(q)`, `q.items()` | as for a state column, in the table's order |
| `specific_heat_transfer[:]` | every process the column has, for `Summary` and `check_solutions` |

A process table has no substance column: its values keep the units they come with (kJ/kg_a from air's enthalpies). It has no ranges either, other than `specific_heat_transfer[:]`.

In `%%kilojoule`, `q[2, 3]` is written $q_{2\to3}$, a process that isn't in the table is an unknown as a missing state's value is, and an undefined name used with two states, `Qdot_loss[2, 3] = …`, adds a column to `processes`. A name that starts like a column the table shows, `q_in` or `w_net`, takes that column's units when it's an unknown.

### Changes in state properties

With `kj.setup("thermo")` or `kj.setup("humid air")`, the table also has a `Delta_` column for each states column with units: `Delta_specific_enthalpy[2, 3]` is `specific_enthalpy[3] - specific_enthalpy[2]`. It's filled in for each of the table's processes whose two states both have the property, and worked out again each time it's read or shown, so it follows the states, as `fix()` fills in what it can look up. A temperature's change is in Δ°C (Δ°F) when temperatures are shown in °C (°F), else in K (°R). Dimensionless columns (`x`, `phase`, `y`, `mf`, `gamma`) have none, and neither do a substance's constants (`M`, `R`, `c_v`, `c_p`).

```python
specific_work[1, 2] = specific_internal_energy[1] - specific_internal_energy[2]
Delta_specific_internal_energy[1, 2]                  # u[2] - u[1], from the states
specific_heat_transfer[2, 3] = Delta_specific_internal_energy[2, 3] + specific_work[2, 3]
kj.processes.add(3, 4)            # a process with no heat or work, for its Δ columns
```

A value set by hand, `Delta_specific_internal_energy[3, 4] = specific_heat_transfer[3, 4] - specific_work[3, 4]`, is kept until both states have u; then their difference replaces it. Reading `Delta_specific_enthalpy[1, 3]` gives the difference for any two states, but only the table's processes are shown. Other presets have the same columns, empty unless you set them.

### Several inlets and outlets

A named process can have several inlets and outlets: a mixing chamber, a heat exchanger's two streams, a burner's fuel and air.

```python
kj.processes.add('mix', [1, 2], 3)           # two inlets, one outlet
kj.processes.add('hx', [1, 3], [2, 4])       # two streams through a heat exchanger
heat_transfer_rate['mix'] = enthalpy_rate_out['mix'] - enthalpy_rate_in['mix']
```

Its `Delta_` columns of amounts, volumes and exergies (`Delta_m`, `Delta_mdot`, `Delta_Vdot`, `Delta_X`, …) are Σ out − Σ in, so `Delta_mass_flow_rate['mix']` is 0 for a steady mixing chamber. Those of per-amount properties (`Delta_h`, `Delta_T`) stay empty: a mixing chamber has no single change in h. `processes['mix'].inlets` and `.outlets` give its states. A path, `processes['mix'].begin` and `.end`, and plots are for one stream in and one out.

### Changes weighted by amount

Every process, with one stream or several, also has columns that weight each state's value by that state's own amount, Σ out − Σ in:

| Column | Gives | Units (kSI) |
| --- | --- | --- |
| `Delta_U`, `Delta_H`, `Delta_S`, `Delta_G` | Σ m·u, m·h, m·s, m·g, out minus in | kJ, kJ/K |
| `Delta_Udot`, `Delta_Hdot`, `Delta_Sdot`, `Delta_Gdot` | the same with mdot | kW, kW/K |
| `H_in`, `H_out`, `Hdot_in`, `Hdot_out` | Σ m·h (Σ mdot·h) over the inlets or the outlets | kJ, kW |

- **Each state's own amount**: `Delta_internal_energy[1, 2]` is `mass[2]*specific_internal_energy[2] - mass[1]*specific_internal_energy[1]`, right for a closed system and for a tank filling or emptying.
- **The amount** is the first of `m_a`, `m_w`, `m` and `N` (as N·M) that the state has and that fits the value, or of `mdot_a`, `mdot_w` and `mdot`, so humid air's h, per kg of dry air, is weighted by m_a.
- **Filled** like the `Delta_` columns, with `kj.setup("thermo")` or `kj.setup("humid air")`, when every state the column uses has the value and an amount, and worked out again when read. For `Delta_G` and `Delta_Gdot`, a state with no `g` of its own uses h − T s, with T absolute whatever it's shown in.
- **Shown**: a `Delta_` column once it has a value, as the others are; `H_in`, `H_out`, `Hdot_in` and `Hdot_out` once the notebook reads or sets one, so a cycle's table doesn't show m·h for each state.
- `Delta_Vol`, `Delta_Vdot`, `Delta_X` and `Delta_Xdot` take m·v, mdot·v, m·phi and mdot·psi for a state with no value of its own in `Vol`, `Vdot`, `X` or `Xdot`.

### Reactions

A process can carry a reaction among its states: any balanced reaction among ideal gases, combustion or not.

```python
kj.processes.add('burner', ['F', 'A'], 'P',
                 reaction="C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18.8 N2")
temperature['F'] = temperature['A'] = Quantity(25, 'degC');  temperature['P'] = Quantity(1000, 'K')
heat_transfer['burner'] = enthalpy_out['burner'] - enthalpy_in['burner']     # kJ, for 1 kmol of C3H8
q_fuel = heat_transfer['burner']/amount['F']                       # kJ/kmol_C3H8
```

- **Streams**: each reactant term, or terms grouped in parentheses, goes to the inlets in order, and each product to the outlets. A side with one state takes all its terms: `kj.processes.add('combustion', 1, 2, reaction="CH4 + 2 O2 -> CO2 + 2 H2O")` for a closed tank.
- **Amounts**: the reaction fills each state's species rows, `amount['A', 'O2']`, and its `N`, each species' coefficient in kmol. `basis=Quantity(1, 'kg_C3H8')` (or kmol) gives one species that amount and scales the rest. Divide by an amount for values per kmol of fuel, or of any species.
- **Substances**: a state with one species becomes that substance; a state with several becomes `kj.Mixture(species='P')`, its composition read from the rows (`mix2` for a state named by a number, as `2`). A state that already has a substance keeps it if it's the same composition; otherwise the reaction raises, naming it, and fills nothing.
- **Sums on the formation basis**: across a reaction, `H_in`, `H_out`, `Delta_H`, `Delta_U`, `Delta_S` and `Delta_G` (and their rates) add Σ N_i h̄_i over each state's species rows, whatever the convention, so the zeros of different substances agree. Each h̄_i, s̄_i and ḡ_i is the state's `h_molar`, `s_molar` or `g_molar` row if it has one (a value from a table, or one `fix()` filled), else the species as an ideal gas at the state's T, and at its partial pressure for s̄ and ḡ. ū_i is h̄_i − R̄T. The rates scale the amounts to the states' mdot.
- **Per-kg changes** (`Delta_h`) across a reaction would compare different substances, so they stay empty; `Delta_T` and `Delta_p` don't.
- **In `%%kilojoule`**, `H_in['burner']` and `H_out['burner']` are written term by term: $\left( N_{\mathrm{CO_2},P}\thinspace\bar h_{\mathrm{CO_2},P} + \dots \right)$, with their values.
- **Running it again** with another reaction replaces its states' species rows, those `kj.equilibrium` filled too. `processes['burner'].reaction` is the reaction.

`kj.reactions.complete("C3H8", air=1.5)` writes out complete combustion with 150 % of the theoretical air, `C3H8 + 7.5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 2.5 O2 + 28.2 N2`, with `.AF`, the air–fuel ratio (kg_a/kg_C3H8), and `.theoretical_O2`. Less than the theoretical air leaves CO or fuel in the products, so that reaction is written out by hand.

### Equilibrium

`kj.equilibrium` finds a mixture's chemical equilibrium. It minimizes the Gibbs function, $G = \sum_j N_j \bar g_j$, under the element balances, as NASA's CEA program does (Gordon and McBride, NASA RP-1311). It works for any reaction, not only combustion:

```python
kj.processes.add('burner', ['F', 'A'], 'P', reaction=kj.reactions.complete('CH4'))
temperature['F'] = temperature['A'] = Quantity(25, 'degC');  pressure['F'] = pressure['A'] = Quantity(1, 'atm')

kj.equilibrium('P', reactants=['F', 'A'], p=pressure['F'], T=Quantity(2500, 'K'))
kj.equilibrium('P', reactants=['F', 'A'], p=pressure['F'], h=enthalpy_in['burner'])   # adiabatic: finds T['P']
heat_transfer['burner'] = enthalpy_out['burner'] - enthalpy_in['burner']                           # with the equilibrium products
```

- **Atoms**: the atoms come from the reactant states' `N` rows. A state with no rows uses its substance and its amount, `N` or else `m`, so air brings its argon. With no `reactants`, the state's own atoms are used, so a reaction's products shift to equilibrium where they are.
- **Species**: the minimum is taken over every neutral NASA gas made of those elements: 160 for C, H, O and N, including CO, OH, NO, H and O. `species=['N2', 'H2', 'NH3']` limits it to the gases you list. Condensed species, such as H2O(L) and C(gr), aren't included yet.
- **T or h**: give `T`, or `h` to find T, either as the whole mixture's enthalpy on the formation basis in kJ (`enthalpy_in['burner']`) or in kJ/kg. This is CEA's "hp" problem; the adiabatic flame temperature of methane with theoretical air (O2 + 3.76 N2) comes out 2224 K. With neither, it uses the state's T; `p` defaults to the state's p.
- **What it fills**: the state's species rows down to a mole fraction of 5×10⁻⁶ (`trace=`, CEA's default), its `N`, `T` and `p`. The state's earlier composition rows are replaced. A state with no substance becomes `kj.Mixture(species='P')`; a state of another substance raises. The species left out hold about 2×10⁻⁵ of the enthalpy, so `H_out` differs from `h=` by that much; `trace=1e-10` keeps them.
- **It's a black box**: `%%kilojoule` shows the problem and the resulting composition as a table, not the steps. The result's `.y`, `.N`, `.T` and `.elements` hold every species, traces too.
- **The textbook's method**, the extent of reaction with $K_p$ from `kj.reactions.Kp`, is an equation for [the solver](solver.md): write $K_p$ in terms of the extent, and declare the extent with bounds, `xi = Unknown("", bounds=(0, 1))`.

### Net sums

`q.net(1, 2, 3, 4)` adds a column's entries around a cycle, from the first state back to it: q₁→₂ + q₂→₃ + q₃→₄ + q₄→₁. The entries keep their signs, so give heat transfer out and work in as negative values. A process with no entry adds nothing. `%%kilojoule` writes the sum out, with a 0 for each process that has no entry, so a wrong sign shows:

```python
w_net = w.net(1, 2, 3, 4)
```

$$w_{\mathrm{net}} = w_{1\to2} + w_{2\to3} + w_{3\to4} + w_{4\to1} = -250\ \mathrm{kJ/kg} + 0 + 600\ \mathrm{kJ/kg} + 0 = 350\ \mathrm{kJ/kg}$$

### Plotting a process

A [property diagram](property-diagrams.md) draws a process from its states: `Ts.plot_process(processes[2, 3])` is `Ts.plot_process(states[2], states[3])`, along the process's path if it has one. Without one, the path comes from the states, as it does for two states: a property that's the same at both (`pressure[3] = pressure[2]`) is held constant, and two states with the same entropy (`specific_entropy[2] = specific_entropy[1]`) are joined by an isentropic line. A named process needs its states first, from `kj.processes.add('comp', 1, 2)`.

Set the path next to the process's analysis: in `%%kilojoule`, `processes[1, 2, 'path'] = 'isentropic'` shows as path<sub>1→2</sub> = isentropic.

### Showing the table

`kj.processes` on a cell's last line shows it, as `kj.processes.display()` does, with processes as $1\to2$ and the `path` column first. `kj.Summary()` shows it after the states table, once it has a process.

