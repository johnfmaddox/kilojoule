"""What an editor's Plots view shows (:mod:`kilojoule.editor`'s
``plots.*``): the plots kiloJoule draws, each drawn in the view from what's
typed there, and the code that draws it in a notebook

Four kinds, in one list:

- a fluid's property diagrams (T-s, p-v, ...) and the psychrometric chart,
  with states of the notebook's states table marked;
- a property of any substance or material against temperature;
- a flow field, a nozzle, a shock and a duct with friction or heating
  (:mod:`kilojoule._flow_plots`);
- the plots and diagrams of :mod:`kilojoule.snippets`, as they are there.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import re
from dataclasses import dataclass
from collections.abc import Collection

from . import _flow_plots as flow
from . import _property_finder as finder

#: a fluid's diagrams: the method's first letters, its name, and what it shows
DIAGRAMS = {
    "Ts": ("T-s diagram", "Temperature against specific entropy: heat is the area under a process, and an isentropic one is a vertical line."),
    "pv": ("p-v diagram", "Pressure against specific volume, on log scales for a fluid with a liquid: work is the area under a process."),
    "ph": ("p-h diagram", "Pressure against specific enthalpy: the diagram refrigeration cycles are drawn on."),
    "hs": ("h-s diagram", "Specific enthalpy against specific entropy, the Mollier diagram: a turbine's work is a vertical distance."),
    "Tv": ("T-v diagram", "Temperature against specific volume."),
    "pT": ("p-T diagram", "Pressure against temperature: the phase diagram, with the saturation line from the triple point to the critical point."),
}
#: the snippets listed here too, by their category there
SNIPPETS = ("Diagrams", "Plots")
#: the size of a picture drawn for the view
_SIZE, _DPI = (5.2, 3.9), 110


@dataclass(frozen=True)
class Field:
    """Something to type or choose before a plot is drawn"""
    name: str
    label: str
    value: str = ""
    hint: str = ""
    choices: tuple = ()


@dataclass(frozen=True)
class Plot:
    """One line of the list"""
    id: str
    name: str
    category: str
    description: str
    fields: tuple = ()
    snippet: object = None  # one of kilojoule.snippets, shown and inserted as it is there

    @property
    def words(self) -> str:
        return f"{self.name} {self.category} {self.description}".lower()


_STATES = Field("states", "states", "", "The states of the notebook's states table to mark, by their IDs: 1, 2, 3")
_FLUID = Field("fluid", "fluid", "water", "A fluid's name or formula, as the Properties view lists them. A gas that's only an ideal gas is drawn as one.")


def items() -> tuple[Plot, ...]:
    """Every plot, in the list's order (the snippets are read each time: a course has its own)"""
    from kilojoule import snippets

    return (*_built(), *(Plot(f"snippet:{s.id}", s.name, s.category, s.description, snippet=s)
                         for category in SNIPPETS for s in snippets.load() if s.category == category))


@functools.lru_cache(maxsize=1)
def _built():
    made = [Plot(id, name, "Property diagrams", description, (_FLUID, _STATES)) for id, (name, description) in DIAGRAMS.items()]
    made.append(Plot("psychrometric", "Psychrometric chart", "Property diagrams",
                     "Humid air's humidity ratio against its temperature, with lines of relative humidity, wet-bulb temperature, "
                     "enthalpy and volume.",
                     (Field("pressure", "pressure", "1 atm", "The air's pressure, with its units: 1 atm, 85 kPa"), _STATES)))
    made.append(Plot("curve", "A property against temperature", "Properties",
                     "One property of a substance or a material over a range of temperatures: a metal's conductivity, an oil's "
                     "viscosity, a gas's specific heat.",
                     (Field("substance", "substance", "copper", "A name or formula, as the Properties view lists them: a solid, a surface, a liquid or a fluid"),
                      Field("property", "property", "thermal_conductivity",
                            "Its name, as the Properties view lists it, or its symbol: density, dynamic_viscosity, c_p, ..."),
                      Field("from", "from", "", "The lowest temperature; blank for where its values start"),
                      Field("to", "to", "", "The highest temperature; blank for where its values end"),
                      Field("units", "units", "K", "The temperatures' units", ("K", "degC", "degF", "degR")),
                      Field("pressure", "pressure", "1 atm", "For a fluid, the pressure it's at, with its units"))))
    made += [Plot(id, name, flow.CATEGORY, description, tuple(Field(*field) for field in fields))
             for id, (name, description, fields) in flow.PLOTS.items()]
    return tuple(made)


def get(id: str) -> Plot:
    for plot in items():
        if plot.id == id:
            return plot
    raise ValueError(f"kiloJoule has no plot {id!r}")


def find(text: str = "") -> list[Plot]:
    """The plots with every word of `text` in a name, a category or what it's for"""
    words = text.lower().split()
    return [plot for plot in items() if all(word in plot.words for word in words)]


# ---------------------------------------------------------------- what's typed


def _values(plot, values):
    """What's typed for each field, or what the field starts with"""
    given = values or {}
    return {f.name: str(given.get(f.name, f.value)).strip() for f in plot.fields}


def _quantity(text, what):
    """A value typed with its units: ``1 atm``, ``85 kPa``"""
    from kilojoule.units import Quantity

    found = re.fullmatch(r"([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*(.*)", text.strip())
    try:
        return Quantity(float(found.group(1)), found.group(2).strip())
    except Exception:
        raise ValueError(f"{what}: {text!r} isn't a value with units, such as 1 atm") from None


def _ids(text):
    """The states named: numbers as numbers, anything else as written"""
    return [int(word) if re.fullmatch(r"\d+", word) else word.strip("'\"") for word in re.split(r"[,\s]+", text.strip()) if word]


def _substance(text, models, what):
    """The Properties view's item a name or formula stands for, among those with one of `models`: it, and the model"""
    found = [item for item in finder.find(text) if set(item.models) & set(models)]
    if not text or not found:
        raise ValueError(f"kiloJoule has no {what} named {text!r}. The Properties view lists them.")
    item = found[0]
    return item, next(model for model in models if model in item.models)


# ---------------------------------------------------------------- drawing


def draw(plot: Plot, values: dict[str, str] | None = None, live: bool = False) -> dict[str, str]:
    """The plot as a picture, from what's typed: ``picture``, data an
    ``<img>`` shows, and ``message``, what there is to say of it or why it
    couldn't be drawn. Nothing of the notebook's is changed, and no figure
    of its own is left open.

    :param live: in the notebook's own kernel, where its states table is: the states named are marked
    """
    try:
        if not live:
            import matplotlib

            matplotlib.use("Agg")  # an editor's own Python has no window to draw in
        with _quietly():
            figure, message = _figure(plot, _values(plot, values), live)
    except Exception as error:
        return {"picture": "", "message": str(error) or type(error).__name__}
    data = io.BytesIO()
    figure.savefig(data, format="png", bbox_inches="tight", dpi=_DPI)
    return {"picture": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii"), "message": message}


def _quietly():
    """Keep what drawing prints or displays (the chart says how far along it is) out of the notebook"""
    try:
        from IPython.utils.capture import capture_output

        return capture_output()
    except ImportError:
        import contextlib

        return contextlib.redirect_stdout(io.StringIO())


def _figure(plot, typed, live):
    from matplotlib.figure import Figure  # (not pyplot's: the notebook's figures are its own)

    if plot.id == "curve":
        return _curve(typed, Figure(figsize=_SIZE))
    if plot.id in flow.PLOTS:
        return flow.figure(plot.id, typed, Figure, _SIZE)
    if plot.id == "psychrometric":
        import matplotlib.pyplot as plt

        from kilojoule import humidair

        chart = humidair.Properties(pressure=_quantity(typed["pressure"], "pressure")).psychrometric_chart()
        plt.close(chart.fig)  # (it makes pyplot's; closed, it's still drawn from)
        chart.fig.set_size_inches(*_SIZE)
    else:
        item, model = _substance(typed["fluid"], ("realfluid", "idealgas"), "fluid")
        chart = getattr(finder.load(item, model), f"{plot.id}_diagram")(fig=Figure(figsize=_SIZE))
    return chart.fig, _mark(chart, _ids(typed["states"]), live)


def _mark(chart, ids, live):
    """Mark the notebook's states on a diagram, where they can be read; what to say of them"""
    if not ids:
        return ""
    if not live:
        return "The states are marked when the notebook draws it."
    import kilojoule

    missing = []
    for id in ids:
        try:
            row = kilojoule.states[id]
            chart.plot_point(row[chart.x_symb], row[chart.y_symb], label=str(id))
        except Exception:
            missing.append(str(id))
    if missing:
        x, y = (finder.words(finder.full_name(name)) for name in (chart.x_symb, chart.y_symb))
        return f"The states table has no {x} and {y} for {', '.join(missing)} yet."
    return ""


def _curve_data(typed):
    """What a property-against-temperature plot draws: the item, its model, the property's full name, the
    temperatures, the values, the keyword arguments besides the temperature, and the range used"""
    import numpy as np

    from kilojoule.units import Quantity

    item, model = _substance(typed["substance"], ("solid", "surface", "liquid", "realfluid", "idealgas", "humidair"), "substance or material")
    if model == "humidair":
        raise ValueError("Humid air's properties depend on its humidity too: the psychrometric chart shows them.")
    thing = finder.load(item, model)
    name, units = finder.full_name(re.sub(r"\s+", "_", typed["property"]), thing), typed["units"]
    if not name or not hasattr(thing, name):
        raise ValueError(f"{item.name} has no property {typed['property']!r}. The Properties view lists what it has.")
    low, high = _range(thing, name, typed, units)
    more = {"pressure": _quantity(typed["pressure"], "pressure")} if model in ("realfluid", "idealgas") else {}
    T = Quantity(np.linspace(low, high, 101), units)
    try:
        y = getattr(thing, name)(temperature=T, **more)
    except TypeError:  # (an ideal gas's that depends on temperature alone)
        y, more = getattr(thing, name)(temperature=T), {}
    return item, model, name, T, y, more, (low, high)


def _range(thing, name, typed, units):
    """The temperatures to plot over, in `units`: what's typed, or else where the property's values start and end"""
    from kilojoule.units import Quantity

    ends = []
    for which, attribute in (("from", "T_min"), ("to", "T_max")):
        if typed[which]:
            try:
                ends.append(float(typed[which]))
            except ValueError:
                raise ValueError(f"{which}: {typed[which]!r} isn't a number") from None
            continue
        known = getattr(thing, attribute, None)
        for key, correlation in (getattr(thing, "correlations", None) or {}).items():
            if finder.full_name(key, thing) == name and getattr(correlation, attribute, None) is not None:
                known = Quantity(getattr(correlation, attribute), "K")
        if known is None or not float(getattr(known, "magnitude", known)) == float(getattr(known, "magnitude", known)):
            raise ValueError(f"Give the temperature the plot goes {which}.")
        if not hasattr(known, "to"):
            known = Quantity(float(known), "K")
        value = known.to(units).magnitude
        # a round number inside the range: a property's last value is often its poorest
        step = 10 ** max(0, len(str(int(abs(value)))) - 2)
        ends.append(-(-value // step) * step if which == "from" else value // step * step)
    if not ends[0] < ends[1]:
        raise ValueError(f"The plot goes from {ends[0]:g} to {ends[1]:g} {units}: the first has to be the lower.")
    return ends


def _curve(typed, figure):
    item, model, name, T, y, more, _ = _curve_data(typed)
    ax = figure.add_subplot(1, 1, 1)
    ax.plot(T, y, "k-")
    ax.set_xlabel(f"Temperature ({finder._plain_units(T.units)})")
    ax.set_ylabel(_axis(name, y))
    ax.set_title(item.name + (f" at {finder._text(more['pressure'])}" if more else ""), fontsize="medium")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return figure, ""


def _axis(name, y):
    """A property's axis label: its name in words, and its units"""
    words = finder.words(name)
    units = finder._plain_units(y.units) if hasattr(y, "units") and str(y.units) not in ("", "dimensionless") else ""
    return words[0].upper() + words[1:] + (f" ({units})" if units else "")


# ---------------------------------------------------------------- code


def _assigned(name, cells):
    """Whether a notebook's cells give a name a value"""
    return any(re.search(rf"^[ \t]*{re.escape(name)}[ \t]*=[^=]", text, re.M) for text in cells)


def _escape(text):
    from .snippets._syntax import escape

    return escape(text)


def code(plot: Plot, values: dict[str, str] | None = None, kj: str = "kj", cells: Collection[str] = (),
         have: Collection[str] = ()) -> str:
    """The code that draws it, as a VS Code snippet (Tab goes through its
    names): with the line that loads the properties, if the notebook's
    `cells` don't have one, and the imports that aren't in `have`

    :raises ValueError: if what's typed names no substance, or no range
    """
    typed = _values(plot, values)
    if plot.id == "curve":
        return _curve_code(typed, kj, cells, have)
    if plot.id in flow.PLOTS:
        return flow.code(plot.id, typed, kj, cells, have, _escape, _assigned)
    lines = []
    if plot.id == "psychrometric":
        variable, name, drawn = "humid_air", "chart", "psychrometric_chart()"
        pressure = _quantity(typed["pressure"], "pressure")
        at_one = abs(pressure.to("atm").magnitude - 1) < 1e-9
        loads = f"{kj}.humidair.Properties(" + ("" if at_one else f'pressure=Quantity({pressure.magnitude:g}, "{_escape(str(pressure.units))}")') + ")"
    else:
        item, model = _substance(typed["fluid"], ("realfluid", "idealgas"), "fluid")
        variable, name, drawn = item.variable, plot.id, f"{plot.id}_diagram()"
        loads = finder._MODELS[model][1].format(kj=kj, name=finder._name(item))
    if not _assigned(variable, cells):
        lines.append(f"${{2:{variable}}} = {_escape(loads)}")
    lines.append(f"${{1:{name}}} = ${{2:{variable}}}.{drawn}")
    ids = _ids(typed["states"])
    if ids:
        lines += [f"for i in ${{3:{_escape(json.dumps(ids))}}}:", f"    $1.plot_state({kj}.states[i])"]
    return "\n".join(lines) + "$0"


def _curve_code(typed, kj, cells, have):
    item, model, name, T, y, more, (low, high) = _curve_data(typed)
    units = typed["units"]
    variable = item.variable
    lines = [line for line, short in (("import numpy as np", "np"), ("import matplotlib.pyplot as plt", "plt")) if short not in have]
    if lines:
        lines.append("")
    if not _assigned(variable, cells):
        lines.append(f"${{1:{variable}}} = {_escape(finder._MODELS[model][1].format(kj=kj, name=finder._name(item)))}")
    lines.append(f'T_plot = Quantity(np.linspace(${{3:{low:g}}}, ${{4:{high:g}}}, 101), "${{5:{units}}}")')
    call = "temperature=T_plot"
    if more:
        pressure = more["pressure"]
        lines.append(f'p_plot = Quantity(${{6:{pressure.magnitude:g}}}, "${{7:{_escape(str(pressure.units))}}}")')
        call += ", pressure=p_plot"
    lines += [
        "fig, ax = plt.subplots(figsize=(6, 3.5))",
        f"ax.plot(T_plot, ${{1:{variable}}}.${{2:{name}}}({call}))",
        f'ax.set_xlabel("Temperature (${{8:{_escape(finder._plain_units(T.units))}}})")',
        f'ax.set_ylabel("${{9:{_escape(_axis(name, y))}}}")',
        "plt.show()$0",
    ]
    return "\n".join(lines)
