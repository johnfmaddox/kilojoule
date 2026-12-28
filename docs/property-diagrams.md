---
title: Property diagrams
updated: 2026-12-27
---

# Property diagrams

A property diagram shows the states of a problem and the processes between them on a pair of property axes: temperature against entropy, pressure against volume, and so on. A substance draws its own diagram, with its saturation dome, and the states come straight from the [states table](tables.md).

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
water = kj.realfluid.Properties("water")
```

The examples use the four states of a steam power cycle with an 85% efficient turbine:

```python
pressure[1], quality[1] = Quantity(10, "kPa"), 0                 # saturated liquid into the pump
kj.states.fix(1, water)
pressure[2], specific_entropy[2] = Quantity(3, "MPa"), specific_entropy[1]               # pumped at constant entropy
kj.states.fix(2, water)
pressure[3], temperature[3] = pressure[2], Quantity(400, "degC")            # boiled and superheated
kj.states.fix(3, water)
pressure[4], specific_enthalpy[4] = pressure[1], specific_enthalpy[3] - 0.85*(specific_enthalpy[3] - water.specific_enthalpy(pressure=pressure[1], specific_entropy=specific_entropy[3]))
kj.states.fix(4, water);
```

## A diagram of a cycle

`water.Ts_diagram()` makes the diagram. `plot_state` puts a state on it, and `plot_process` draws the line between two states.

```python
Ts = water.Ts_diagram()
for state in [1, 2, 3, 4]:
    Ts.plot_state(kj.states[state])
Ts.plot_process(kj.states[1], kj.states[2], path="isentropic")
Ts.plot_process(kj.states[2], kj.states[3], path="isobaric")
Ts.plot_process(kj.states[3], kj.states[4], path="nonideal")
Ts.plot_process(kj.states[4], kj.states[1], path="isobaric");
```

<!-- kj:output -->
> [!example] Output
>
> ![Temperature-Specific Entropy Diagram for water](_static/guides/property-diagrams-1.png)
>
> *Temperature-Specific Entropy Diagram for water*
<!-- kj:end -->

- The axes are in the notebook's units, with temperature in the unit `kj.setup(..., T=...)` names.
- A state is labeled with its ID in the table. `plot_state(kj.states[3], label="turbine inlet")` gives it another label.
- The semicolon on the last line keeps the cell from printing what the last call returned.

## The diagrams

Each is a method of the property object. All of them take the same calls afterward.

| Method | Axes |
| --- | --- |
| `Ts_diagram()` | temperature against specific entropy |
| `pv_diagram()` | pressure against specific volume, on logarithmic axes |
| `Tv_diagram()` | temperature against specific volume |
| `ph_diagram()` | pressure against specific enthalpy |
| `hs_diagram()` | specific enthalpy against specific entropy (a Mollier diagram) |
| `pT_diagram()` | pressure against temperature |
| `property_diagram(x="s", y="h")` | any two properties |

```python
pv = water.pv_diagram()
for state in [1, 2, 3, 4]:
    pv.plot_state(kj.states[state])
pv.plot_process(kj.states[2], kj.states[3], path="isobaric")
pv.plot_process(kj.states[3], kj.states[4], path="nonideal")
pv.plot_process(kj.states[4], kj.states[1], path="isobaric");
```

<!-- kj:output -->
> [!example] Output
>
> ![Pressure-Specific Volume Diagram for water](_static/guides/property-diagrams-2.png)
>
> *Pressure-Specific Volume Diagram for water*
<!-- kj:end -->

- **A real fluid** (`kj.realfluid`) draws its saturation dome. `saturation=False` leaves it out.
- **An ideal gas** (`kj.idealgas`) has the same diagrams, with no dome.
- **Units of your own:** `water.property_diagram(x="s", y="T", y_units="K")`.

## The path of a process

`path=` says how the line between two states is drawn.

| `path=` | The line |
| --- | --- |
| `"isobaric"`, `"isothermal"`, `"isochoric"`, `"isenthalpic"`, `"isentropic"` | along the property held constant |
| `"nonideal"` | a real compressor or turbine: a curve from the first state to the second, which have different entropies |
| `"straight"` | a straight line between the two |
| not given | found from the states: a property that's the same at both is held constant, and otherwise the line is dashed and straight |

A process from the [processes table](tables.md#plotting-a-process) draws the same way, and carries its path with it: `Ts.plot_process(kj.processes[2, 3])`.

## Lines of constant property

A diagram can show lines of constant pressure, temperature, volume, enthalpy or entropy, to read it against. Each call takes the value to hold constant, and `label=` for text along the line: `Ts.plot_isobar(Quantity(1, "MPa"), label="1 MPa")`.

| Call | The line |
| --- | --- |
| `plot_isobar(p)` | constant pressure |
| `plot_isotherm(T)` | constant temperature |
| `plot_isochor(v)` | constant specific volume |
| `plot_isenthalp(h)` | constant specific enthalpy |
| `plot_isentrop(s)` | constant specific entropy |
| `plot_iso_line("x", 0.9, ...)` | any property held constant, such as a quality |

## Finishing a figure

A diagram is a Matplotlib figure, and the rest of Matplotlib works on it.

| Call | What it does |
| --- | --- |
| `Ts.xlim(0, 9)`, `Ts.ylim(0, 500)` | the range of an axis, in the axis's units |
| `Ts.text(x, y, "boiler")`, `Ts.annotate(...)` | text on the diagram |
| `Ts.plot(xs, ys)` | a line of your own |
| `Ts.ax`, `Ts.fig` | the Matplotlib axes and figure, for anything else |
| `Ts.show(caption="...")` | show the figure with a caption, which the PDF keeps |

For a psychrometric chart, see [Humid air](humid-air.md#the-psychrometric-chart). For schematics of the equipment itself, see [Figures](figures.md).

## From here

- [State and process tables](tables.md): where the states come from.
- [Substances](substances.md): the property objects that draw the diagrams.
- [The VS Code extension](editor.md): its Snippets view has a T-s diagram of a cycle to start from.
