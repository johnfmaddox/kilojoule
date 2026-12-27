"""
    thermo
    ~~~~~~
    Thermodynamic-cycle schematic elements, built on `schemdraw`:
    turbines, compressors, pumps, heat exchangers, shafts, valves, and
    pipes/state labels for connecting them.

    Importing it makes the figure style (:mod:`kilojoule.figures`)
    schemdraw's default, so a plain ``schemdraw.Drawing()`` has it.
    Settings made before the import are kept, and
    ``schemdraw.config()`` after it gives schemdraw's own look.
"""
import inspect

from schemdraw.schemdraw import config, schemdrawstyle

from kilojoule.figures import schemdraw_style


def _use_figure_style():
    """The figure style for each setting that's still schemdraw's own"""
    own = {name: p.default for name, p in inspect.signature(config).parameters.items()}
    for name, value in schemdraw_style().items():
        if schemdrawstyle.get(name) == own[name]:
            schemdrawstyle[name] = value


_use_figure_style()

# from .flow import Box, RoundBox, Subroutine, Data, Start, Ellipse, Decision, Connect, Process, RoundProcess
# from .flow import Terminal, Circle, State, StateEnd
from .turbine import Turbine
from .compressor import Compressor
from .pump import Pump
from .hx import HX
from .shaft import Shaft
from .valve import Valve, Throttle
from .pipe import StateLabelInline, Crossover, Pipe

__all__ = [
    "Turbine",
    "Compressor",
    "Pump",
    "Shaft",
    "HX",
    "Valve",
    "Throttle",
    "StateLabelInline",
    "Crossover",
    "Pipe",
]
