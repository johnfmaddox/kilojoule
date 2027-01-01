"""What the solid mechanics tools share: the values they are given, which
must come with their units, and the ways a solved tool is shown

:mod:`kilojoule.stress`, :mod:`kilojoule.sections` and
:mod:`kilojoule.beams` are built on these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _tools
from .units import Quantity

if TYPE_CHECKING:
    from .formulas import Formula

_EXAMPLES = {"Pa": "Quantity(80, 'MPa')", "m": "Quantity(2, 'm')", "N": "Quantity(10, 'kN')", "N*m": "Quantity(5, 'kN*m')",
             "N/m": "Quantity(3, 'kN/m')", "deg": "Quantity(30, 'deg')", "m^4": "Quantity(8.6e-6, 'm^4')",
             "m^2": "Quantity(400, 'mm^2')"}


def given(value: Any, units: str, what: str) -> Any:
    """`value`, which must be a quantity in units that convert to `units`

    :raises TypeError: for a plain number, which says nothing of its units
    :raises ValueError: for a quantity in units of another kind
    """
    if not hasattr(value, "units"):
        raise TypeError(f"give {what} with its units, such as {_EXAMPLES.get(units, f'Quantity(..., {units!r})')}: "
                        f"{value!r} is a plain number")
    try:
        value.to(units)
    except Exception as error:
        raise ValueError(f"{what} must be in {units} or units that convert ({error})") from None
    return value


def plain(value: Any, what: str) -> Any:
    """`value` as a quantity without units; a plain number is one already

    :raises ValueError: for a quantity with units
    """
    return _tools.quantity(value, "", what)


def number(value: Any, units: str) -> float:
    """A quantity's number in `units`"""
    return _tools.number(value, units)


def q(value: float, units: str) -> Any:
    """A number as a quantity in `units`"""
    return Quantity(float(value), units)


class Tool:
    """What a solved tool offers: the formulas it rests on, and itself as
    a table"""

    _formulas: list = []

    def _note(self, *names: str) -> None:
        self._formulas = _tools.used(*dict.fromkeys(names))

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    def _kj_steps_(self, stages: Any) -> str:
        return self.steps()._kj_steps_(stages)

    def _rows(self) -> list:
        raise NotImplementedError

    def table(self) -> str:
        """The solution, as text to print

        A state of stress, a strain, a section and a beam each print
        theirs the same way::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            print(state.table())      # "sigma_1 = 85 MPa", "sigma_2 = 0 MPa", ..., "Tresca stress = 130 MPa"
            beam = kj.beams.simply_supported(Quantity(4, "m")).force(Quantity(10, "kN"), x=Quantity(2, "m"))
            print(beam.table())       # "reaction of the pin at 0 m = 5 kN", ..., "largest bending moment = 10 kN⋅m at 2 m"

        :returns: a line that names what was solved, then a line for each
            result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self) -> str:
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"
