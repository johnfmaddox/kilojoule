"""Dimensional analysis: ``kj.dimensional``

:func:`pi_groups` finds the dimensionless groups of the variables of a
problem, by the Buckingham Pi theorem::

    groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                      repeating=["rho", "V", "D"])
    groups              # the dimensional matrix, and each group
    groups[0].value(F=..., rho=..., V=..., D=...)
    groups[1].solve("V", like=prototype, rho=..., D=..., mu=...)     # the model's speed for the same group

A group whose form is a familiar one is named: the Reynolds, Froude,
Weber and Strouhal numbers, a force or a pressure coefficient, and a few
more. The theorem is a formula of :mod:`kilojoule.formulas` too, and in
a ``%%kilojoule`` cell a line that ends in the groups shows the steps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import TYPE_CHECKING, Any

from . import _tools
import sympy
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Group", "Groups", "pi_groups"]

#: the base dimensions in the order a dimensional matrix lists them, with their letters
DIMENSIONS = (("[mass]", "M"), ("[length]", "L"), ("[time]", "T"), ("[temperature]", "Θ"), ("[current]", "I"),
              ("[substance]", "N"), ("[luminosity]", "J"))

#: kinds of variable, each by its dimensions: mass, length, time, temperature
_KINDS = {
    "length": (0, 1, 0, 0), "velocity": (0, 1, -1, 0), "density": (1, -3, 0, 0), "viscosity": (1, -1, -1, 0),
    "kinematic viscosity": (0, 2, -1, 0), "acceleration": (0, 1, -2, 0), "surface tension": (1, 0, -2, 0),
    "pressure": (1, -1, -2, 0), "force": (1, 1, -2, 0), "frequency": (0, 0, -1, 0), "time": (0, 0, 1, 0),
    "power": (1, 2, -3, 0), "flow rate": (0, 3, -1, 0), "torque": (1, 2, -2, 0), "mass flow rate": (1, 0, -1, 0),
}
#: familiar groups, each by the power of each kind of variable in it
_NAMED = (
    ("Reynolds number", {"density": 1, "velocity": 1, "length": 1, "viscosity": -1}),
    ("Reynolds number", {"velocity": 1, "length": 1, "kinematic viscosity": -1}),
    ("Reynolds number", {"density": 1, "frequency": 1, "length": 2, "viscosity": -1}),
    ("Froude number", {"velocity": 1, "acceleration": Fraction(-1, 2), "length": Fraction(-1, 2)}),
    ("Froude number squared", {"velocity": 2, "acceleration": -1, "length": -1}),
    ("Weber number", {"density": 1, "velocity": 2, "length": 1, "surface tension": -1}),
    ("Euler number, a pressure coefficient", {"pressure": 1, "density": -1, "velocity": -2}),
    ("force coefficient, as a drag or lift coefficient is", {"force": 1, "density": -1, "velocity": -2, "length": -2}),
    ("Strouhal number", {"frequency": 1, "length": 1, "velocity": -1}),
    ("power coefficient", {"power": 1, "density": -1, "frequency": -3, "length": -5}),
    ("flow coefficient", {"flow rate": 1, "frequency": -1, "length": -3}),
    ("head coefficient", {"acceleration": 1, "length": -1, "frequency": -2}),
    ("torque coefficient", {"torque": 1, "density": -1, "velocity": -2, "length": -3}),
    ("capillary number", {"viscosity": 1, "velocity": 1, "surface tension": -1}),
    ("Bond number", {"density": 1, "acceleration": 1, "length": 2, "surface tension": -1}),
)


def _units_of(value: Any) -> Any:
    """The units a variable was given by: a units' text, or a quantity"""
    if hasattr(value, "units"):
        return value.units
    return Quantity(1, str(value)).units


def _dimensions(units: Any) -> tuple:
    """The power of each base dimension in `units`, as exact fractions"""
    found = Quantity(1, units).dimensionality
    return tuple(Fraction(found.get(name, 0)).limit_denominator(1000) for name, _ in DIMENSIONS)


def _power(name: str, power: Fraction, latex: bool) -> str:
    if power == 1:
        return name
    if latex:
        shown = str(power) if power.denominator == 1 else f"{power.numerator}/{power.denominator}"
        return f"{name}^{{{shown}}}"
    return f"{name}**{power}" if power.denominator == 1 else f"{name}**({power.numerator}/{power.denominator})"


class Group:
    """One dimensionless group: the variables in it, each to a power::

        groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                          repeating=["rho", "V", "D"])
        group = groups[0]
        group.expression            # "F/(rho*V**2*D**2)"
        group.name                  # "force coefficient, as a drag or lift coefficient is"
        group.value(F=Quantity(2, "N"), rho=Quantity(998, "kg/m^3"), V=Quantity(2, "m/s"),
                    D=Quantity(5, "cm"))        # 0.2004, for a 5 cm sphere in water at 2 m/s

    :param powers: the power of each variable in the group, by name
    :param names: how each variable is written in mathematics, by name
    :param kinds: the kind of variable each is, where its units say
    """

    def __init__(self, powers: Mapping[str, Fraction], names: Mapping[str, str], kinds: Mapping[str, str]) -> None:
        self.powers = {name: Fraction(power) for name, power in powers.items() if power != 0}
        self._names, self._kinds = dict(names), dict(kinds)

    def _product(self, latex: bool) -> str:
        top = [(name, power) for name, power in self.powers.items() if power > 0]
        bottom = [(name, -power) for name, power in self.powers.items() if power < 0]
        written = (lambda name: self._names.get(name, name)) if latex else (lambda name: name)
        join = r"\," if latex else "*"
        above = join.join(_power(written(name), power, latex) for name, power in top) or "1"
        below = join.join(_power(written(name), power, latex) for name, power in bottom)
        if not below:
            return above
        if latex:
            return rf"\frac{{{above}}}{{{below}}}"
        return f"{above}/({below})" if len(bottom) > 1 else f"{above}/{below}"

    @property
    def expression(self) -> str:
        """The group as Python would write it: ``rho*V*D/mu``"""
        return self._product(latex=False)

    @property
    def latex(self) -> str:
        """The group as LaTeX mathematics"""
        return self._product(latex=True)

    @property
    def name(self) -> str | None:
        """What the group is called, where its form is a familiar one
        (or the inverse of one); ``None`` otherwise"""
        found: dict = {}
        for variable, power in self.powers.items():
            kind = self._kinds.get(variable)
            if kind is None:
                return None
            found[kind] = found.get(kind, 0) + power
        if set(found) == {"length"} and found["length"] == 0 and len(self.powers) == 2:
            return "ratio of lengths"
        found = {kind: power for kind, power in found.items() if power != 0}
        for name, form in _NAMED:
            form = {kind: Fraction(power) for kind, power in form.items()}
            if found == form:
                return name
            if found == {kind: -power for kind, power in form.items()}:
                return f"1 over the {name}"
        return None

    def value(self, **values: Any) -> Quantity:
        """The group's value for values of its variables::

            groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                              repeating=["rho", "V", "D"])
            drag = groups[0]            # F/(rho*V**2*D**2)
            drag.value(F=Quantity(2, "N"), rho=Quantity(998, "kg/m^3"), V=Quantity(2, "m/s"),
                       D=Quantity(5, "cm"))     # 0.2004: a 5 cm sphere in water at 2 m/s, with a drag of 2 N

        :param **values: a quantity for each variable in the group
        :returns: the group, which has no units
        :raises ValueError: for values whose units don't cancel
        """
        missing = [name for name in self.powers if name not in values]
        if missing:
            raise TypeError(f"the group {self.expression} needs {', '.join(missing)}")
        found = 1
        for name, power in self.powers.items():
            found = found*values[name]**(float(power) if power.denominator != 1 else int(power))
        try:
            return found.to("")
        except Exception:
            raise ValueError(f"those values don't make {self.expression} dimensionless: it comes to {found.units:~P}") from None

    def solve(self, unknown: str, like: Any, **values: Any) -> Quantity:
        """The value of one variable that gives the group a value: a
        model's speed that matches a prototype's Reynolds number, say::

            groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                              repeating=["rho", "V", "D"])
            reynolds = groups[1]        # mu/(rho*V*D)
            Pi_prototype = reynolds.value(rho=Quantity(1.2, "kg/m^3"), V=Quantity(30, "m/s"), D=Quantity(2, "m"),
                                          mu=Quantity(18, "uPa*s"))     # a 2 m body in air at 30 m/s
            reynolds.solve("V", like=Pi_prototype, rho=Quantity(998, "kg/m^3"), D=Quantity(20, "cm"),
                           mu=Quantity(1, "mPa*s"))     # (20.04 ± 0.94) m/s: its tenth-scale model, in water

        :param unknown: the name of the variable to find
        :param like: the value the group is to have, such as
            ``group.value(...)`` for the prototype
        :param **values: a quantity for each other variable in the group
        :returns: the variable's value, in units made of the others'
        """
        if unknown not in self.powers:
            raise ValueError(f"{unknown} isn't in the group {self.expression}")
        rest = Group({name: power for name, power in self.powers.items() if name != unknown}, self._names, self._kinds)
        target = like.to("") if hasattr(like, "units") else Quantity(float(like), "")
        found = (target/_product_of(rest, values))**(1/float(self.powers[unknown]))
        return found.to_base_units() if hasattr(found, "to_base_units") else found

    def __repr__(self):
        named = f" ({self.name})" if self.name else ""
        return f"Group({self.expression}){named}"

    def _repr_latex_(self):
        return f"${self.latex}$"


def _product_of(group: Group, values: Mapping[str, Any]) -> Any:
    missing = [name for name in group.powers if name not in values]
    if missing:
        raise TypeError(f"give a value for {', '.join(missing)}")
    found = Quantity(1.0, "")
    for name, power in group.powers.items():
        found = found*values[name]**(float(power) if power.denominator != 1 else int(power))
    return found


class Groups:
    """The dimensionless groups of a problem, from :func:`pi_groups`: a
    list of :class:`Group`, with how they were found::

        groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                          repeating=["rho", "V", "D"])
        groups.count, groups.rank       # 2 groups: 5 variables less the rank, 3
        groups[1]                       # Group(mu/(rho*V*D)) (1 over the Reynolds number)
        for group in groups:
            print(group.expression, group.name)

    :param variables: each variable's dimensions, by name
    :param repeating: the repeating variables' names
    :param groups: the groups found
    :param rank: the rank of the dimensional matrix
    """

    def __init__(self, variables: Mapping[str, tuple], repeating: Sequence[str], groups: Sequence[Group], rank: int) -> None:
        self.variables, self.repeating, self.groups, self.rank = dict(variables), list(repeating), list(groups), int(rank)
        self._formulas = _tools.used("fluids.buckingham_pi_theorem")

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        return iter(self.groups)

    def __getitem__(self, index: int) -> Group:
        return self.groups[index]

    @property
    def count(self) -> int:
        """How many groups there are: the number of variables less the
        rank of their dimensional matrix"""
        return len(self.groups)

    @property
    def dimensions(self) -> list[str]:
        """The letters of the base dimensions the variables have among
        them: M, L, T and so on"""
        return [letter for index, (_, letter) in enumerate(DIMENSIONS) if any(row[index] for row in self.variables.values())]

    @property
    def matrix(self) -> list[list[Fraction]]:
        """The dimensional matrix: a row for each base dimension the
        variables have, a column for each variable, in the order given"""
        used = [index for index in range(len(DIMENSIONS)) if any(row[index] for row in self.variables.values())]
        return [[row[index] for row in self.variables.values()] for index in used]

    @property
    def formulas(self) -> list[Formula]:
        """The formula of :mod:`kilojoule.formulas` that the groups rest
        on, the Buckingham Pi theorem"""
        return list(self._formulas)

    def _matrix_table(self) -> str:
        names = list(self.variables)
        lines = ["| | " + " | ".join(names) + " |", "| --- |" + " --- |"*len(names)]
        for letter, row in zip(self.dimensions, self.matrix):
            lines.append(f"| {letter} | " + " | ".join(str(value) for value in row) + " |")
        return "\n".join(lines)

    def table(self) -> str:
        """The dimensional matrix and the groups, as text to print::

            groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                              repeating=["rho", "V", "D"])
            print(groups.table())
            # Groups(5 variables, rank 3, 2 groups)
            # | | F | rho | V | D | mu |
            # | --- | --- | --- | --- | --- | --- |
            # | M | 1 | 1 | 0 | 0 | 1 |
            # | L | 1 | -3 | 1 | 1 | -1 |
            # | T | -2 | 0 | -1 | 0 | -1 |
            # rank 3: 5 variables less 3 is 2 groups
            # Pi_1 = F/(rho*V**2*D**2)   (force coefficient, as a drag or lift coefficient is)
            # Pi_2 = mu/(rho*V*D)   (1 over the Reynolds number)

        :returns: the text: the matrix as a table, then a line for its
            rank and one for each group
        """
        lines = [repr(self), self._matrix_table(), f"rank {self.rank}: {len(self.variables)} variables less {self.rank} is "
                 f"{self.count} group{'s' if self.count != 1 else ''}"]
        for number, group in enumerate(self.groups, start=1):
            lines.append(f"Pi_{number} = {group.expression}" + (f"   ({group.name})" if group.name else ""))
        return "\n".join(lines)

    def steps(self) -> Steps:
        """How the groups are found, as the lines of a ``%%kilojoule``
        cell: the dimensional matrix, its rank, the repeating variables,
        and the powers that make each group dimensionless::

            groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                              repeating=["rho", "V", "D"])
            print(groups.steps().source)    # the lines, to copy into a %%kilojoule cell
            groups.steps()                  # as a cell's last line: those lines, worked out and shown

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        count, total = self.count, len(self.variables)
        lines = ['"**Dimensional analysis.** Each variable\'s dimensions, as the power of each base dimension in it, make '
                 'the dimensional matrix:"', '"""\n' + self._matrix_table() + '\n"""',
                 f'"Its rank is {self.rank}: that many of the variables\' dimensions are independent. By the Buckingham Pi '
                 'theorem, the variables make as many dimensionless groups as there are variables beyond the rank:"',
                 "#= formulas.buckingham_pi_theorem", f"k = kj.formulas.buckingham_pi_theorem(n={total}, r={self.rank})"]
        if self.repeating:
            lines.append(f'"The repeating variables, {", ".join(self.repeating)}, have all {self.rank} independent dimensions '
                         'among them and make no group by themselves. Each other variable is multiplied by powers of them, '
                         'chosen so that every base dimension cancels:"')
        rows = ["| Group | | Is |", "| --- | --- | --- |"]
        for number, group in enumerate(self.groups, start=1):
            rows.append(f"| $\\Pi_{number}$ | ${group.latex}$ | {group.name or ''} |")
        lines.append('r"""\n' + "\n".join(rows) + '\n"""')        # (a raw string: the groups' LaTeX has backslashes)
        if count:
            lines.append('"The relation among the variables is then a relation among the groups alone: one of them is a '
                         'function of the others. A model and its prototype behave alike where their groups are equal."')
        return Steps("\n".join(lines), {})

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _repr_markdown_(self):
        rows = ["| Group | | Is |", "| --- | --- | --- |"]
        for number, group in enumerate(self.groups, start=1):
            rows.append(f"| $\\Pi_{number}$ | ${group.latex}$ | {group.name or ''} |")
        return "\n".join(rows)

    def __repr__(self):
        return (f"Groups({len(self.variables)} variables, rank {self.rank}, {self.count} "
                f"group{'s' if self.count != 1 else ''})")


def pi_groups(variables: Mapping[str, Any], repeating: Sequence[str] | None = None,
              names: Mapping[str, str] | None = None) -> Groups:
    """The dimensionless groups of a problem's variables, by the
    Buckingham Pi theorem

    Each variable that isn't a repeating one is multiplied by powers of
    the repeating variables that cancel its dimensions, which makes one
    group for each. A variable with no dimensions, an angle or a ratio,
    is a group by itself.

    The drag of a sphere depends on the fluid's density and viscosity,
    its speed and the sphere's diameter::

        groups = kj.dimensional.pi_groups({"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"},
                                          repeating=["rho", "V", "D"])
        groups                      # as a cell's last line: a table of the two groups
        groups[0].expression        # "F/(rho*V**2*D**2)", a force coefficient
        groups[1].name              # "1 over the Reynolds number"

    :param variables: the variables, by name: each with its units as
        text, or a quantity whose units are taken. The first is usually
        the one the others determine.
    :param repeating: the names of the repeating variables, as many as
        the rank of the dimensional matrix, with independent dimensions
        (default: the first such set among the variables after the
        first)
    :param names: how a variable is written in mathematics, by name,
        as LaTeX: ``{"rho": r"\\rho"}`` (default: Greek letters' names
        are written as the letters)
    :returns: the groups
    :raises ValueError: for repeating variables that aren't independent
    """
    if len(variables) < 2:
        raise ValueError("dimensional analysis needs two variables or more")
    rows = {str(name): _dimensions(_units_of(value)) for name, value in variables.items()}
    used = [index for index in range(len(DIMENSIONS)) if any(row[index] for row in rows.values())]
    matrix = sympy.Matrix([[sympy.Rational(rows[name][index].numerator, rows[name][index].denominator) for name in rows]
                           for index in used]) if used else sympy.zeros(0, len(rows))
    rank = int(matrix.rank()) if used else 0
    order = list(rows)
    column = {name: matrix[:, position] for position, name in enumerate(order)} if used else {}

    def independent(chosen):
        return bool(used) and sympy.Matrix.hstack(*(column[name] for name in chosen)).rank() == rank

    dimensionless = [name for name in order if not any(rows[name])]
    if repeating is None:
        candidates = [name for name in order[1:] if name not in dimensionless] + [name for name in order[:1]
                                                                                  if name not in dimensionless]
        repeating = next((list(chosen) for chosen in combinations(candidates, rank) if independent(chosen)), []) if rank else []
    else:
        repeating = [str(name) for name in repeating]
        unknown = [name for name in repeating if name not in rows]
        if unknown:
            raise ValueError(f"{', '.join(unknown)} isn't among the variables")
        if len(repeating) != rank:
            raise ValueError(f"the dimensional matrix has rank {rank}, so there are {rank} repeating variables, not "
                             f"{len(repeating)}")
        if rank and not independent(repeating):
            raise ValueError(f"{', '.join(repeating)} don't have independent dimensions: some product of their powers has "
                             "none, so they can't be the repeating variables together")
    written = {name: _written(name) for name in order}
    written.update({str(name): text for name, text in (names or {}).items()})
    kinds = {}
    for name in order:
        key = tuple(int(value) if value.denominator == 1 else value for value in rows[name][:4])
        if not any(rows[name][4:]):
            kinds[name] = next((kind for kind, form in _KINDS.items() if form == key), None)
    kinds = {name: kind for name, kind in kinds.items() if kind}
    groups = []
    base = sympy.Matrix.hstack(*(column[name] for name in repeating)) if repeating else None
    for name in order:
        if name in repeating:
            continue
        powers = {name: Fraction(1)}
        if name not in dimensionless and base is not None:
            unknowns = sympy.symbols(f"a0:{len(repeating)}")
            found = sympy.linsolve((base, -column[name]), *unknowns)
            solution = next(iter(found))
            for repeated, power in zip(repeating, solution):
                powers[repeated] = Fraction(int(power.p), int(power.q))
        groups.append(Group(powers, written, kinds))
    return Groups(rows, repeating, groups, rank)


_GREEK = ("alpha", "beta", "gamma", "delta", "epsilon", "eta", "theta", "kappa", "lambda", "mu", "nu", "rho", "sigma", "tau",
          "phi", "omega", "Delta", "Omega")


def _written(name: str) -> str:
    """A variable's name as LaTeX: a Greek letter's name as the letter,
    and what follows an underscore as a subscript"""
    head, _, tail = name.partition("_")
    if head in _GREEK:
        head = "\\" + head
    elif len(head) > 1:
        head = rf"\mathrm{{{head}}}"
    if tail in _GREEK:
        tail = "\\" + tail
    return f"{head}_{{{tail}}}" if tail else head
