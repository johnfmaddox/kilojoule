"""The fluid flow plots of an editor's Plots view
(:mod:`kilojoule._plot_finder` lists them with the others): a flow field
from its two velocity components, a nozzle at a back pressure, the curve
of deflection against shock angle, a duct's Fanno or Rayleigh line, a
pump on a pipe line (its curve over the line's, and the grade lines), an
open channel's water surface and its specific energy, the force on a
pipe bend, the velocity across a pipe of a liquid that isn't Newtonian,
the law of the wall, and the velocity across a pipe in turbulent flow.
Each is drawn in the view from what's typed there, by the tool of
:mod:`kilojoule.flow`, :mod:`kilojoule.compressible`,
:mod:`kilojoule.pipes`, :mod:`kilojoule.channels`,
:mod:`kilojoule.rheology` or :mod:`kilojoule.wall` whose plot it is, and
written into a notebook as the lines that make that tool and draw it.

A flow field's components are typed as numbers: expressions of x and y,
the numbers of the two coordinates in their units, that give the numbers
of the velocity in its units. They're read as mathematics only (numbers,
x, y, the operators and a few functions), never run as code.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Collection
from typing import Any

CATEGORY = "Fluid flow"

#: the functions a velocity component can use: the name typed -> sympy's
FUNCTIONS = {"sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "sqrt": "sqrt", "ln": "log", "log": "log",
             "arctan": "atan", "atan": "atan", "arctan2": "atan2", "atan2": "atan2", "sinh": "sinh", "cosh": "cosh",
             "tanh": "tanh"}

_GAS = ("gas", "gas", "air", "A gas's name or formula, as the Properties view lists them, taken as an ideal gas; or its "
        "ratio of specific heats, such as 1.4")
_NO_YES = ("no", "yes")
_PUMPS = ("one", "two in series", "two in parallel")
_SECTIONS = ("trapezoid", "rectangle", "triangle", "circle")
#: an open channel, which two plots draw
_CHANNEL = (
    ("section", "section", "trapezoid", "The shape of the channel's cross-section", _SECTIONS),
    ("b", "width", "6 m", "The width of the bed, or a pipe's diameter, with its units; a triangle has none"),
    ("z", "side slope", "2", "How far a side goes out for a unit it rises; a rectangle and a pipe have none"),
    ("Q", "flow rate", "11 m^3/s", "The volume flow rate, with its units"),
    ("n", "Manning's n", "0.025", "Manning's roughness coefficient, with lengths in meters"),
    ("slope", "bed slope", "0.0016", "The bed's drop for a unit of length; 0 for a level bed"),
)
#: a pipe line with a pump, which two plots draw
_LINE = (
    ("rho", "density", "998 kg/m^3", "The liquid's density, with its units"),
    ("mu", "viscosity", "1.0 mPa*s", "The liquid's dynamic viscosity, with its units"),
    ("L", "pipe length", "120 m", "The pipe's length, with its units"),
    ("D", "pipe diameter", "10 cm", "The pipe's inner diameter, with its units"),
    ("roughness", "roughness", "0.045 mm", "The roughness height of the pipe's wall; 0 mm for a smooth pipe"),
    ("K", "fittings' K", "4.5", "The loss coefficients of the pipe's fittings added up; an exit into a tank is 1"),
    ("static", "static head", "12 m", "How much higher the liquid is delivered than it is taken from"),
    ("Q", "pump flows", "0, 10, 20, 30 L/s", "The flow rates of points on the pump's curve, with their units after the last"),
    ("H", "pump heads", "40, 37, 28, 13 m", "The pump's head at each of those flow rates, with their units after the last"),
    ("pumps", "pumps", "one", "One pump, or two like pumps together", _PUMPS),
)

#: each plot: its name, what it shows, and its fields as (name, label, value, hint, choices)
PLOTS = {
    "flow_field": ("Flow field", "The streamlines of a velocity field in a plane, with its stagnation points and the "
                   "streamlines through them, from its two components.", (
                       ("u", "u", "8 + 3*x", "The x component of the velocity: an expression of x and y, in numbers"),
                       ("v", "v", "-3*y", "The y component of the velocity, the same way"),
                       ("velocity", "velocity units", "m/s", "The units of what u and v give"),
                       ("length", "length units", "m", "The units x and y are in"),
                       ("x", "x from, to", "0, 10", "The window's range of x: two numbers"),
                       ("y", "y from, to", "-5, 5", "The window's range of y: two numbers"),
                       ("streamlines", "streamlines", "21", "How many streamlines, with the same flow between each two"),
                       ("vectors", "vectors", "no", "Velocity vectors on a grid, over the streamlines", _NO_YES),
                       ("color", "color by", "nothing", "A field shown as filled contours behind the streamlines",
                        ("nothing", "speed", "vorticity")))),
    "nozzle": ("Nozzle at a back pressure", "A converging-diverging nozzle, with the Mach number and the pressure along "
               "it and the shock where one stands. Leave the exit's area blank for a nozzle that only converges.", (
                   _GAS,
                   ("T_0", "stagnation temperature", "300 K", "The temperature of the gas in the reservoir, with its units"),
                   ("p_0", "stagnation pressure", "500 kPa", "The pressure in the reservoir, with its units"),
                   ("A_throat", "throat area", "10 cm^2", "The area of the throat, with its units"),
                   ("A_exit", "exit area", "30 cm^2", "The area of the exit; blank for a nozzle that only converges"),
                   ("p_back", "back pressure", "250 kPa", "The pressure the nozzle discharges into"))),
    "oblique_chart": ("Oblique shock chart", "The angle a shock turns a supersonic flow through against the shock's own "
                      "angle, at one Mach number: the weak and the strong shock of a deflection, and the largest "
                      "deflection an attached shock gives.", (
                          _GAS,
                          ("Ma", "Mach number", "2", "The Mach number ahead of the shock, above 1"),
                          ("theta", "deflection", "10 deg", "The angle the flow is turned through, with its units"),
                          ("shock", "shock", "weak", "Which of the two shocks that give the deflection is marked",
                           ("weak", "strong")))),
    "fanno_line": ("Fanno line", "The states a gas can have in a duct of constant area with friction, on "
                   "temperature-entropy axes, with a duct's inlet and outlet marked on it.", (
                       _GAS,
                       ("Ma", "Mach number in", "0.3", "The Mach number at the duct's inlet"),
                       ("T", "temperature in", "300 K", "The temperature at the inlet, with its units"),
                       ("p", "pressure in", "200 kPa", "The pressure at the inlet, with its units"),
                       ("f", "friction factor", "0.02", "The Darcy friction factor, averaged along the duct"),
                       ("L", "length", "10 m", "The duct's length, with its units"),
                       ("D", "diameter", "5 cm", "The duct's hydraulic diameter, with its units"))),
    "rayleigh_line": ("Rayleigh line", "The states a gas can have when it's heated or cooled in a duct of constant area "
                      "without friction, on temperature-entropy axes, with a duct's inlet and outlet marked on it.", (
                          _GAS,
                          ("Ma", "Mach number in", "0.2", "The Mach number at the duct's inlet"),
                          ("T", "temperature in", "500 K", "The temperature at the inlet, with its units"),
                          ("p", "pressure in", "400 kPa", "The pressure at the inlet, with its units"),
                          ("q", "heat added", "600 kJ/kg", "The heat added for a unit of the gas's mass; negative for cooling"))),
    "pump_system": ("Pump and system curves", "A pump's curve over a pipe line's, with the operating point where they "
                    "meet: the flow rate the pump drives through the line, and the head it gives there.", _LINE),
    "water_profile": ("Water surface profile", "The water surface of an open channel where the depth changes gradually, "
                      "from a place where the depth is known, over the bed, with the normal and critical depths. It is "
                      "followed to where it ends unless a depth to reach is given.", _CHANNEL + (
                          ("y", "depth", "1.6 m", "The depth where the profile starts, with its units"),
                          ("to", "to depth", "", "The depth to follow it to; blank to follow it to where it ends"))),
    "channel_energy": ("Specific energy of a channel", "The specific energy of an open channel's flow against its depth, "
                       "with a depth marked and the depth it pairs with: the one with the same energy, or the one "
                       "across a hydraulic jump.", _CHANNEL + (
                           ("y", "depth", "0.4 m", "The depth to mark on the curve, with its units"),
                           ("pair", "paired with", "alternate depth", "The other depth to mark: the one with the same "
                            "specific energy, or the one after a hydraulic jump", ("alternate depth", "hydraulic jump")))),
    "bend_force": ("Force on a pipe bend", "A bend, a reducer or a nozzle with the force the flow puts on it, by the "
                   "momentum balance on the fluid inside. An angle of 0 is a reducer or a nozzle.", (
                       ("angle", "angle", "90 deg", "The angle the flow is turned through, with its units"),
                       ("D_in", "diameter in", "30 cm", "The diameter the flow comes in by, with its units"),
                       ("D_out", "diameter out", "20 cm", "The diameter it leaves by, with its units"),
                       ("Q", "flow rate", "0.2 m^3/s", "The volume flow rate, with its units"),
                       ("rho", "density", "998 kg/m^3", "The fluid's density, with its units"),
                       ("p_in", "pressure in", "150 kPa", "The gage pressure where the flow comes in"),
                       ("p_out", "pressure out", "", "The gage pressure where it leaves, such as 0 kPa for a nozzle into "
                        "the atmosphere; blank to find it from the energy balance"),
                       ("K", "loss coefficient", "0", "The bend's loss coefficient, on the velocity head where the flow leaves"))),
    "pipe_profile": ("Velocity of a non-Newtonian liquid in a pipe", "The velocity across a pipe of a power-law fluid or a "
                     "Bingham plastic in laminar flow, beside a Newtonian fluid's parabola at the same flow rate.", (
                         ("model", "fluid", "power law", "The model of the fluid", ("power law", "Bingham plastic")),
                         ("K", "K", "2.5", "A power-law fluid's consistency index, the number in Pa s^n"),
                         ("n", "n", "0.6", "A power-law fluid's flow behavior index; below 1 it thins as it is sheared"),
                         ("tau_y", "yield stress", "8 Pa", "A Bingham plastic's yield stress, with its units"),
                         ("mu_p", "plastic viscosity", "20 mPa*s", "A Bingham plastic's plastic viscosity, with its units"),
                         ("rho", "density", "1050 kg/m^3", "The fluid's density, with its units"),
                         ("D", "pipe diameter", "5 cm", "The pipe's inner diameter, with its units"),
                         ("L", "pipe length", "20 m", "The length the pressure drop is over, with its units"),
                         ("Q", "flow rate", "1 L/s", "The volume flow rate, with its units"))),
    "wall_law": ("Law of the wall", "The velocity near a smooth wall in turbulent flow against the distance from it, in "
                 "wall units and in millimeters, with distances marked on it. The wall is a flat plate's, a distance from "
                 "its leading edge, or a pipe's.", (
                     ("wall", "wall", "flat plate", "Whose wall it is", ("flat plate", "pipe")),
                     ("U", "velocity", "20 m/s", "The stream's velocity over the plate, or the pipe's mean velocity"),
                     ("size", "distance or diameter", "1.5 m", "The distance from the plate's leading edge, or the pipe's "
                      "diameter, with its units"),
                     ("rho", "density", "1.2 kg/m^3", "The fluid's density, with its units"),
                     ("mu", "viscosity", "18 uPa*s", "The fluid's dynamic viscosity, with its units"),
                     ("y", "mark at", "0.05, 2 mm", "Distances from the wall to mark, with their units after the last; "
                      "blank for none"))),
    "turbulent_pipe": ("Velocity across a pipe in turbulent flow", "The mean velocity across a smooth pipe by the law of "
                       "the wall and by the power law, beside a laminar flow's parabola at the same flow rate.", (
                           ("V", "mean velocity", "2 m/s", "The pipe's mean velocity, with its units"),
                           ("D", "pipe diameter", "10 cm", "The pipe's inner diameter, with its units"),
                           ("rho", "density", "998 kg/m^3", "The fluid's density, with its units"),
                           ("mu", "viscosity", "1 mPa*s", "The fluid's dynamic viscosity, with its units"),
                           ("n", "power law's n", "7", "The power law's exponent: 7 suits Reynolds numbers near 100,000"))),
    "grade_lines": ("Grade lines of a pipe line", "The energy and hydraulic grade lines along a pipe line with a pump at "
                    "its start: the head the liquid has at each place, and that head less its velocity head.", _LINE),
}
#: the plots of a pipe line with a pump
_PIPES = ("pump_system", "grade_lines")
#: the plots of an open channel
_CHANNELS = ("water_profile", "channel_energy")
#: the plots of one tool each, made and drawn alike
_ONE_TOOL = ("bend_force", "pipe_profile")


# ------------------------------------------------------------- what's typed


def _number(text, what):
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what}: {text!r} isn't a number") from None


def _plain(number):
    """A number as it's written in code: 2, not 2.0"""
    return f"{number:g}"


def _range(text, what):
    """Two numbers, the low one first: ``0, 10``"""
    parts = [part for part in re.split(r"[,\s]+", text.strip()) if part]
    if len(parts) != 2:
        raise ValueError(f"{what}: give two numbers, from and to, such as 0, 10")
    low, high = (_number(part, what) for part in parts)
    if not low < high:
        raise ValueError(f"{what}: it goes from {low:g} to {high:g}, and the first has to be the lower")
    return low, high


def _valued(text, what):
    """A value typed with its units, as ``(number text, units)``: ``300 K``"""
    found = re.fullmatch(r"([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*(.*)", text.strip())
    if not found:
        raise ValueError(f"{what}: {text!r} isn't a value with its units, such as 300 K")
    _number(found.group(1), what)
    return found.group(1), found.group(2).strip()


def _quantity(text, what, like):
    """A typed value as a quantity, checked to be in units like `like`"""
    from .units import Quantity

    number, units = _valued(text, what)
    try:
        if not units and like in ("deg", "rad"):
            raise ValueError("an angle with no units would be read as radians")
        value = Quantity(float(number), units)
        value.to(like)
    except Exception:
        raise ValueError(f"{what}: {text!r} isn't in units such as {like}") from None
    return value


def _listed(text, what, like):
    """Values typed with their units after the last, as ``(number texts, units)``: ``0, 10, 20 L/s``"""
    from .units import Quantity

    found = re.fullmatch(r"\s*([-+0-9.eE,\s]+?)\s*([^\d\s,][^,]*)?\s*", text)
    parts = [part for part in re.split(r"[,\s]+", found.group(1).strip()) if part] if found else []
    if len(parts) < 2:
        raise ValueError(f"{what}: give two values or more with their units, such as 0, 10, 20 {like}")
    units = (found.group(2) or "").strip()
    for part in parts:
        _number(part, what)
    try:
        Quantity(1, units).to(like)
    except Exception:
        raise ValueError(f"{what}: {text!r} isn't in units such as {like}") from None
    return parts, units


def _line(typed):
    """The pipe line typed, solved with its pump"""
    from . import pipes
    from .units import Quantity

    flows, flow_units = _listed(typed["Q"], "pump flows", "L/s")
    heads, head_units = _listed(typed["H"], "pump heads", "m")
    if len(flows) != len(heads):
        raise ValueError(f"The pump's curve has {len(flows)} flow rates and {len(heads)} heads: give a head for each flow rate")
    pump = pipes.Pump(Q=Quantity([float(flow) for flow in flows], flow_units),
                      H=Quantity([float(head) for head in heads], head_units))
    pump = {"one": pump, "two in series": pump.in_series(2), "two in parallel": pump.in_parallel(2)}[typed["pumps"]]
    pipe = pipes.Pipe(L=_quantity(typed["L"], "pipe length", "m"), D=_quantity(typed["D"], "pipe diameter", "m"),
                      roughness=_quantity(typed["roughness"], "roughness", "mm"), K=_number(typed["K"], "fittings' K"))
    line = pipes.System(pipe, rho=_quantity(typed["rho"], "density", "kg/m^3"), mu=_quantity(typed["mu"], "viscosity", "Pa*s"),
                        static_head=_quantity(typed["static"], "static head", "m"))
    return line.solve(pump=pump)


def _section(typed, kj=None):
    """The channel section typed: the section itself, or with `kj` the text that makes it in a notebook"""
    from . import channels

    kind = typed["section"]
    width = None if kind == "triangle" else _quantity(typed["b"], "width", "m")
    slope = None if kind in ("rectangle", "circle") else _number(typed["z"], "side slope")
    if kj is None:
        return {"trapezoid": lambda: channels.Trapezoid(b=width, z=slope), "rectangle": lambda: channels.Rectangle(b=width),
                "triangle": lambda: channels.Triangle(z=slope), "circle": lambda: channels.Circle(D=width)}[kind]()
    size = None if width is None else _written(typed["b"], "width")
    return {"trapezoid": f"{kj}.channels.Trapezoid(b={size}, z={typed['z'].strip()})",
            "rectangle": f"{kj}.channels.Rectangle(b={size})", "triangle": f"{kj}.channels.Triangle(z={typed['z'].strip()})",
            "circle": f"{kj}.channels.Circle(D={size})"}[kind]


def _channel(typed):
    """The open channel typed"""
    from . import channels

    return channels.Channel(_section(typed), Q=_quantity(typed["Q"], "flow rate", "m^3/s"), n=_number(typed["n"], "Manning's n"),
                            slope=_number(typed["slope"], "bed slope"))


def _surface(id, typed):
    """What an open-channel plot draws: the channel, and its profile or its jump"""
    channel = _channel(typed)
    depth = _quantity(typed["y"], "depth", "m")
    if id == "water_profile":
        return channel, channel.profile(depth, to=_quantity(typed["to"], "to depth", "m") if typed["to"].strip() else None)
    if typed["pair"] == "hydraulic jump":
        return channel, channel.jump(depth)
    return channel, [depth, channel.alternate_depth(depth)]


def _bend(typed):
    """The pipe bend typed"""
    from . import pipes

    return pipes.Bend(angle=_quantity(typed["angle"], "angle", "deg"), D_in=_quantity(typed["D_in"], "diameter in", "m"),
                      D_out=_quantity(typed["D_out"], "diameter out", "m"), Q=_quantity(typed["Q"], "flow rate", "m^3/s"),
                      rho=_quantity(typed["rho"], "density", "kg/m^3"), p_in=_quantity(typed["p_in"], "pressure in", "kPa"),
                      p_out=_quantity(typed["p_out"], "pressure out", "kPa") if typed["p_out"].strip() else None,
                      K=_number(typed["K"], "loss coefficient"))


def _liquid(typed):
    """The pipe flow of the liquid typed, solved at its flow rate"""
    from . import rheology

    density = _quantity(typed["rho"], "density", "kg/m^3")
    if typed["model"] == "power law":
        index = _number(typed["n"], "n")
        if not index > 0:
            raise ValueError("n: the flow behavior index must be positive")
        from .units import Quantity

        fluid = rheology.PowerLaw(K=Quantity(_number(typed["K"], "K"), f"Pa*s**{index!r}"), n=index, rho=density)
    else:
        fluid = rheology.Bingham(tau_y=_quantity(typed["tau_y"], "yield stress", "Pa"),
                                 mu_p=_quantity(typed["mu_p"], "plastic viscosity", "Pa*s"), rho=density)
    flow = rheology.PipeFlow(fluid, D=_quantity(typed["D"], "pipe diameter", "m"), L=_quantity(typed["L"], "pipe length", "m"))
    flow.solve(Q=_quantity(typed["Q"], "flow rate", "m^3/s"))
    if not flow.laminar:
        raise ValueError(f"The flow is turbulent, at a generalized Reynolds number of {float(flow.Re.magnitude):.4g}: the "
                         "velocity across the pipe is known for laminar flow. Try a lower flow rate.")
    return flow


def _marks(text):
    """The distances typed to mark on the law of the wall: ``(number texts, units)``, or none"""
    if not text.strip():
        return [], ""
    found = re.fullmatch(r"\s*([-+0-9.eE,\s]+?)\s*([^\d\s,][^,]*)\s*", text)
    parts = [part for part in re.split(r"[,\s]+", found.group(1).strip()) if part] if found else []
    if not parts:
        raise ValueError(f"mark at: {text!r} isn't distances with their units, such as 0.05, 2 mm")
    for part in parts:
        _number(part, "mark at")
    _quantity(f"{parts[0]} {found.group(2)}", "mark at", "m")
    return parts, found.group(2).strip()


def _wall(typed):
    """The wall typed, and the distances to mark on it"""
    from . import wall
    from .units import Quantity

    fluid = dict(rho=_quantity(typed["rho"], "density", "kg/m^3"), mu=_quantity(typed["mu"], "viscosity", "Pa*s"))
    speed, size = _quantity(typed["U"], "velocity", "m/s"), _quantity(typed["size"], "distance or diameter", "m")
    made = wall.Wall.of_plate(U=speed, x=size, **fluid) if typed["wall"] == "flat plate" else wall.Wall.of_pipe(V=speed, D=size, **fluid)
    parts, units = _marks(typed["y"])
    return made, (Quantity([float(part) for part in parts], units) if parts else None)


def _pipe_profile(typed):
    """The turbulent pipe profile typed"""
    from . import wall

    return wall.PipeProfile(V=_quantity(typed["V"], "mean velocity", "m/s"), D=_quantity(typed["D"], "pipe diameter", "m"),
                            rho=_quantity(typed["rho"], "density", "kg/m^3"), mu=_quantity(typed["mu"], "viscosity", "Pa*s"),
                            n=_number(typed["n"], "power law's n"))


def _written(text, what):
    """A typed value as a notebook writes it: ``Quantity(300, "K")``, or a plain number"""
    number, units = _valued(text, what)
    return f'Quantity({number}, "{units}")' if units else number


class _Reader(ast.NodeVisitor):
    """Checks that an expression is mathematics of x and y alone"""

    def __init__(self, what):
        self.what, self.functions = what, set()

    def generic_visit(self, node):
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Call, ast.Load, ast.Add, ast.Sub,
                   ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)
        if not isinstance(node, allowed):
            raise ValueError(f"{self.what}: write it with numbers, x, y, + - * / ** and {', '.join(sorted(FUNCTIONS))}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"{self.what}: {node.value!r} isn't a number")
        if isinstance(node, ast.Name) and node.id not in ("x", "y", "pi", *FUNCTIONS):
            raise ValueError(f"{self.what}: {node.id!r} isn't x, y, pi or a function it knows; give a number in its place")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords:
                raise ValueError(f"{self.what}: its functions are {', '.join(sorted(FUNCTIONS))}")
            self.functions.add(node.func.id)
        super().generic_visit(node)


def _component(text, what):
    """A typed velocity component: its syntax tree, checked, and the functions it uses"""
    try:
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError(f"{what}: {text!r} isn't an expression of x and y, such as 8 + 3*x") from None
    reader = _Reader(what)
    reader.visit(tree)
    return tree, reader.functions


def _expression(text, what, x, y):
    """A typed component as a sympy expression of the symbols `x` and `y`"""
    import sympy

    tree, _ = _component(text, what)
    names = {"x": x, "y": y, "pi": sympy.pi, **{name: getattr(sympy, real) for name, real in FUNCTIONS.items()}}
    try:
        found = eval(compile(tree, "<velocity>", "eval"), {"__builtins__": {}}, names)  # noqa: S307  (checked: mathematics only)
    except Exception as error:
        raise ValueError(f"{what}: {error}") from None
    return sympy.sympify(found)


def _for_a_notebook(text, what):
    """A typed component as a notebook writes it: of ``x_`` and ``y_``, the coordinates' numbers, with
    sympy's functions by name"""

    class Named(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in ("x", "y"):
                return ast.copy_location(ast.Name(f"{node.id}_", ast.Load()), node)
            if node.id == "pi" or node.id in FUNCTIONS:
                return ast.copy_location(ast.Attribute(ast.Name("sympy", ast.Load()), FUNCTIONS.get(node.id, "pi"), ast.Load()), node)
            return node

    tree, functions = _component(text, what)
    uses = bool(functions) or any(isinstance(node, ast.Name) and node.id == "pi" for node in ast.walk(tree))
    return ast.unparse(Named().visit(tree)), uses


def _gas(text, kj="kj"):
    """The gas typed: ``(what the tools take, how a notebook writes it, a name for it)``: a property
    object for a name, or a ratio of specific heats for a number"""
    from . import _plot_finder as plots
    from . import _property_finder as finder

    text = text.strip()
    try:
        gamma = float(text)
    except ValueError:
        item, _ = plots._substance(text, ("idealgas",), "ideal gas")
        return finder.load(item, "idealgas"), finder._MODELS["idealgas"][1].format(kj=kj, name=finder._name(item)), item.variable
    if not gamma > 1:
        raise ValueError("gas: a ratio of specific heats is above 1, such as 1.4")
    return gamma, text, None


# ----------------------------------------------------------------- drawing


def _styled(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    return ax


def _field(typed):
    """The flow field typed, and its window"""
    from . import flow
    from ._showcalc import calculus
    from ._tensors import _fields
    from .units import Quantity

    try:
        Quantity(1, typed["velocity"]).to("m/s"), Quantity(1, typed["length"]).to("m")
    except Exception:
        raise ValueError("Give units of a velocity, such as m/s, and of a length, such as m") from None
    x, y = (calculus.Variable(typed["length"], name=name) for name in ("x", "y"))
    symbols = [calculus._variable_parts(variable)[0] for variable in (x, y)]
    parts = [Quantity(_expression(typed[name], name, *symbols), typed["velocity"]) for name in ("u", "v")]
    return flow.Field(_fields._vector(parts), _fields.Cartesian(x, y)), _range(typed["x"], "x"), _range(typed["y"], "y")


def _tool(id, typed):
    """The compressible flow tool a plot draws, solved with what's typed"""
    from . import compressible

    gas, _, _ = _gas(typed["gas"])
    if id == "nozzle":
        return compressible.Nozzle(
            gas, T_0=_quantity(typed["T_0"], "stagnation temperature", "K"), p_0=_quantity(typed["p_0"], "stagnation pressure", "kPa"),
            A_throat=_quantity(typed["A_throat"], "throat area", "m^2"),
            A_exit=_quantity(typed["A_exit"], "exit area", "m^2") if typed["A_exit"] else None,
            p_back=_quantity(typed["p_back"], "back pressure", "kPa"))
    if id == "oblique_chart":
        return compressible.ObliqueShock(gas, Ma=_number(typed["Ma"], "Mach number"), theta=_quantity(typed["theta"], "deflection", "deg"),
                                         strong=typed["shock"] == "strong")
    state = dict(Ma=_number(typed["Ma"], "Mach number in"), T=_quantity(typed["T"], "temperature in", "K"),
                 p=_quantity(typed["p"], "pressure in", "kPa"))
    if id == "fanno_line":
        return compressible.Fanno(gas, f=_number(typed["f"], "friction factor"), L=_quantity(typed["L"], "length", "m"),
                                  D=_quantity(typed["D"], "diameter", "m"), **state)
    return compressible.Rayleigh(gas, q=_quantity(typed["q"], "heat added", "kJ/kg"), **state)


def figure(id: str, typed: dict[str, str], Figure: Any, size: tuple) -> tuple[Any, str]:
    """A fluid flow plot on a figure of its own, from what's typed, and what there is to say of it

    :param Figure: Matplotlib's figure class (not pyplot's: a notebook's figures are its own)
    :param size: the figure's size, in inches
    """
    from ._uncertainty import _core as uncertainty

    with uncertainty.untracked():  # what's typed here is exact: a picture, not a measurement
        if id == "flow_field":
            field, x, y = _field(typed)
            made = Figure(figsize=size)
            field.plot(x=x, y=y, streamlines=int(_number(typed["streamlines"], "streamlines")), vectors=typed["vectors"] == "yes",
                       color=None if typed["color"] == "nothing" else typed["color"], ax=made.add_subplot(1, 1, 1))
            said = [] if field.is_incompressible else ["Its velocity has a divergence, so it has no stream function."]
            said.append("It has no vorticity." if field.is_irrotational else "It has vorticity.")
            return made, " ".join(said)
        if id == "wall_law":
            wall, marks = _wall(typed)
            made = Figure(figsize=(size[0], size[1]*1.12))
            wall.plot(y=marks, ax=_styled(made.add_subplot(1, 1, 1)))
            return made, (f"The friction velocity is {_said(wall.u_tau)}. A y+ of 1 is {_said(wall.y(1))} from the wall, and the "
                          f"logarithmic layer starts {_said(wall.y(30))} from it.")
        if id == "turbulent_pipe":
            profile = _pipe_profile(typed)
            made = Figure(figsize=size)
            profile.plot(ax=_styled(made.add_subplot(1, 1, 1)))
            return made, (f"At a Reynolds number of {float(profile.Re.magnitude):.4g}, the velocity on the axis is "
                          f"{_said(profile.U_max)} by the law of the wall and {_said(profile.U_max_power)} by the power law.")
        if id == "bend_force":
            bend = _bend(typed)
            made = Figure(figsize=size)
            bend.plot(ax=made.add_subplot(1, 1, 1))
            return made, (f"The fluid pushes on the bend with {_said(bend.force)}, at {_said(bend.direction)} from the way "
                          f"it comes in; it leaves at {_said(bend.p_out)}.")
        if id == "pipe_profile":
            flow = _liquid(typed)
            made = Figure(figsize=size)
            flow.plot(ax=_styled(made.add_subplot(1, 1, 1)))
            plug = f", with a plug of radius {_said(flow.plug_radius)}" if typed["model"] != "power law" else ""
            return made, (f"Laminar, at a Reynolds number of {float(flow.Re.magnitude):.4g}: a pressure drop of "
                          f"{_said(flow.pressure_drop)}{plug}.")
        if id in _CHANNELS:
            channel, found = _surface(id, typed)
            made = Figure(figsize=size)
            ax = made.add_subplot(1, 1, 1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if id == "water_profile":
                found.plot(ax=ax)
                return made, (f"{'A' if found.kind[0] == 'C' else 'An'} {found.kind} profile: {_said(abs(found.length))} "
                              f"{found.direction}, to a depth of {_said(found.y_end)}. The critical depth is "
                              f"{_said(channel.critical_depth)}" + (
                                  f" and the normal depth {_said(channel.normal_depth)}." if channel.kind in (
                                      "mild", "steep", "critical") else "; the bed has no normal depth."))
            _styled(ax)
            if isinstance(found, list):
                channel.plot(depths=found, ax=ax)
                return made, (f"The depth with the same specific energy is {_said(found[1])}. The critical depth is "
                              f"{_said(channel.critical_depth)}.")
            found.plot(ax=ax)
            return made, (f"The jump goes to a depth of {_said(found.y_2)} and loses {_said(found.head_loss)} of head: "
                          f"{'an' if found.kind[0] in 'ou' else 'a'} {found.kind} jump, at a Froude number of "
                          f"{float(found.Fr_1.magnitude):.3g}.")
        if id in _PIPES:
            line = _line(typed)
            made = Figure(figsize=size)
            ax = _styled(made.add_subplot(1, 1, 1))
            line.plot(ax=ax) if id == "pump_system" else line.plot_grade_lines(ax=ax)
            return made, (f"The pump runs at {_said(line.Q)} against a head of {_said(line.head)}, of which "
                          f"{_said(line.head_loss)} is lost in the pipe.")
        tool = _tool(id, typed)
        if id == "nozzle":
            made = Figure(figsize=(size[0], size[1]*1.35))
            axes = made.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [0.9, 1, 1], "hspace": 0.12})
            for ax in axes[1:]:
                _styled(ax)
            tool.plot(ax=axes)
            flow = f", {_said(tool.m_dot)}" if tool._has("m_dot") else ""
            return made, f"{tool.regime[0].upper()}{tool.regime[1:]}: Mach {float(tool.Ma_exit.magnitude):.4g} at the exit{flow}."
        made = Figure(figsize=size)
        ax = _styled(made.add_subplot(1, 1, 1))
        if id == "oblique_chart":
            tool.plot(ax=ax, chart=True)
            return made, (f"The shock is at {_said(tool.beta)}, with Mach {float(tool.Ma_2.magnitude):.4g} behind it. The largest "
                          f"deflection at this Mach number is {_said(tool.theta_max)}.")
        tool.plot(ax=ax)
        shock = f" A shock stands {_said(tool.x_shock)} from the inlet." if tool._has("x_shock") else ""
        return made, f"Mach {float(tool.Ma_1.magnitude):.4g} in, {float(tool.Ma_2.magnitude):.4g} out.{shock}"


def _said(value):
    from . import _property_finder as finder

    return finder._text(value)


# ------------------------------------------------------------------- code


def code(id: str, typed: dict[str, str], kj: str = "kj", cells: Collection[str] = (), have: Collection[str] = (),
         escape: Any = str, assigned: Any = None) -> str:
    """The lines that draw a fluid flow plot in a notebook, as a VS Code snippet

    :param have: the short names the notebook has imported (``plt``)
    :param escape: writes text for a snippet
    :param assigned: says whether the notebook's `cells` give a name a value
    :raises ValueError: if what's typed doesn't make the plot
    """
    lines = []
    if id == "flow_field":
        _field(typed)  # (what's typed is checked as it's drawn)
        (u, uses_u), (v, uses_v) = (_for_a_notebook(typed[name], name) for name in ("u", "v"))
        if uses_u or uses_v:
            lines += ["import sympy", ""]
        x, y = _range(typed["x"], "x"), _range(typed["y"], "y")
        more = "".join([f", streamlines={int(_number(typed['streamlines'], 'streamlines'))}" if typed["streamlines"] != "21" else "",
                        ", vectors=True" if typed["vectors"] == "yes" else "",
                        f", color='{typed['color']}'" if typed["color"] != "nothing" else ""])
        lines += [f"x = {kj}.Variable('{typed['length']}', name='x')", f"y = {kj}.Variable('{typed['length']}', name='y')",
                  "x_, y_ = x.magnitude, y.magnitude   # the coordinates' numbers, which the velocity is written with",
                  f"u = Quantity({u}, '{typed['velocity']}')", f"v = Quantity({v}, '{typed['velocity']}')",
                  f"flow = {kj}.flow.Field({kj}.vector([u, v]), {kj}.Cartesian(x, y))",
                  f"flow.plot(x=({_plain(x[0])}, {_plain(x[1])}), y=({_plain(y[0])}, {_plain(y[1])}){more})"]
        return escape("\n".join(lines)) + "$0"
    if id == "wall_law":
        _wall(typed)  # (what's typed is checked as it's drawn)
        fluid = f"rho={_written(typed['rho'], 'density')}, mu={_written(typed['mu'], 'viscosity')}"
        speed, size = _written(typed["U"], "velocity"), _written(typed["size"], "distance or diameter")
        lines.append(f"wall = {kj}.wall.Wall.of_plate(U={speed}, x={size}, {fluid})" if typed["wall"] == "flat plate" else
                     f"wall = {kj}.wall.Wall.of_pipe(V={speed}, D={size}, {fluid})")
        parts, units = _marks(typed["y"])
        lines.append(f'wall.plot(y=Quantity([{", ".join(parts)}], "{units}"))' if parts else "wall.plot()")
        return escape("\n".join(lines)) + "$0"
    if id == "turbulent_pipe":
        _pipe_profile(typed)
        power = "" if typed["n"].strip() == "7" else f", n={typed['n'].strip()}"
        lines += [f"profile = {kj}.wall.PipeProfile(V={_written(typed['V'], 'mean velocity')}, D={_written(typed['D'], 'pipe diameter')}, "
                  f"rho={_written(typed['rho'], 'density')}, mu={_written(typed['mu'], 'viscosity')}{power})", "profile.plot()"]
        return escape("\n".join(lines)) + "$0"
    if id == "bend_force":
        _bend(typed)  # (what's typed is checked as it's drawn)
        more = "".join([f", p_out={_written(typed['p_out'], 'pressure out')}" if typed["p_out"].strip() else "",
                        f", K={typed['K'].strip()}" if _number(typed["K"], "loss coefficient") else ""])
        lines += [f"bend = {kj}.pipes.Bend(angle={_written(typed['angle'], 'angle')}, D_in={_written(typed['D_in'], 'diameter in')}, "
                  f"D_out={_written(typed['D_out'], 'diameter out')},",
                  f"    Q={_written(typed['Q'], 'flow rate')}, rho={_written(typed['rho'], 'density')}, "
                  f"p_in={_written(typed['p_in'], 'pressure in')}{more})", "bend.plot()"]
        return escape("\n".join(lines)) + "$0"
    if id == "pipe_profile":
        _liquid(typed)
        density = _written(typed["rho"], "density")
        if typed["model"] == "power law":
            index = typed["n"].strip()
            lines.append(f'fluid = {kj}.rheology.PowerLaw(K=Quantity({typed["K"].strip()}, "Pa*s**{index}"), n={index}, rho={density})')
        else:
            lines.append(f"fluid = {kj}.rheology.Bingham(tau_y={_written(typed['tau_y'], 'yield stress')}, "
                         f"mu_p={_written(typed['mu_p'], 'plastic viscosity')}, rho={density})")
        lines += [f"flow = {kj}.rheology.PipeFlow(fluid, D={_written(typed['D'], 'pipe diameter')}, "
                  f"L={_written(typed['L'], 'pipe length')})", f"flow.solve(Q={_written(typed['Q'], 'flow rate')})", "flow.plot()"]
        return escape("\n".join(lines)) + "$0"
    if id in _CHANNELS:
        _surface(id, typed)  # (what's typed is checked as it's drawn)
        depth = _written(typed["y"], "depth")
        lines.append(f"canal = {kj}.channels.Channel({_section(typed, kj)}, Q={_written(typed['Q'], 'flow rate')}, "
                     f"n={typed['n'].strip()}, slope={typed['slope'].strip()})")
        if id == "water_profile":
            to = f", to={_written(typed['to'], 'to depth')}" if typed["to"].strip() else ""
            lines += [f"profile = canal.profile({depth}{to})", "profile.plot()"]
        elif typed["pair"] == "hydraulic jump":
            lines += [f"jump = canal.jump({depth})", "jump.plot()"]
        else:
            lines += [f"y_1 = {depth}", "y_2 = canal.alternate_depth(y_1)", "canal.plot(depths=[y_1, y_2])"]
        return escape("\n".join(lines)) + "$0"
    if id in _PIPES:
        _line(typed)  # (what's typed is checked as it's drawn)
        (flows, flow_units), (heads, head_units) = _listed(typed["Q"], "pump flows", "L/s"), _listed(typed["H"], "pump heads", "m")
        together = {"one": "pump", "two in series": "pump.in_series(2)", "two in parallel": "pump.in_parallel(2)"}[typed["pumps"]]
        lines += [f"pipe = {kj}.pipes.Pipe(L={_written(typed['L'], 'pipe length')}, D={_written(typed['D'], 'pipe diameter')}, "
                  f"roughness={_written(typed['roughness'], 'roughness')}, K={typed['K'].strip()})",
                  f"pump = {kj}.pipes.Pump(Q=Quantity([{', '.join(flows)}], \"{flow_units}\"), "
                  f"H=Quantity([{', '.join(heads)}], \"{head_units}\"))",
                  f"line = {kj}.pipes.System(pipe, rho={_written(typed['rho'], 'density')}, mu={_written(typed['mu'], 'viscosity')},",
                  f"    static_head={_written(typed['static'], 'static head')})",
                  f"line.solve(pump={together})",
                  "line.plot()" if id == "pump_system" else "line.plot_grade_lines()"]
        return escape("\n".join(lines)) + "$0"
    _tool(id, typed)
    _, loads, variable = _gas(typed["gas"], kj)
    gas = variable or loads
    if variable and not (assigned and assigned(variable, cells)):
        lines.append(f"{variable} = {loads}")
    if id == "nozzle":
        exit_area = f", A_exit={_written(typed['A_exit'], 'exit area')}" if typed["A_exit"] else ""
        lines += [f"nozzle = {kj}.compressible.Nozzle({gas}, T_0={_written(typed['T_0'], 'stagnation temperature')}, "
                  f"p_0={_written(typed['p_0'], 'stagnation pressure')},",
                  f"    A_throat={_written(typed['A_throat'], 'throat area')}{exit_area}, "
                  f"p_back={_written(typed['p_back'], 'back pressure')})", "nozzle.plot()"]
    elif id == "oblique_chart":
        strong = ", strong=True" if typed["shock"] == "strong" else ""
        lines += [f"shock = {kj}.compressible.ObliqueShock({gas}, Ma={typed['Ma']}, theta={_written(typed['theta'], 'deflection')}{strong})",
                  "shock.plot(chart=True)"]
    else:
        state = f"Ma={typed['Ma']}, T={_written(typed['T'], 'temperature in')}, p={_written(typed['p'], 'pressure in')}"
        if id == "fanno_line":
            lines += [f"pipe = {kj}.compressible.Fanno({gas}, {state},", f"    f={typed['f']}, L={_written(typed['L'], 'length')}, "
                      f"D={_written(typed['D'], 'diameter')})", "pipe.plot()"]
        else:
            lines += [f"duct = {kj}.compressible.Rayleigh({gas}, {state}, q={_written(typed['q'], 'heat added')})", "duct.plot()"]
    return escape("\n".join(lines)) + "$0"
