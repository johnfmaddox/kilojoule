"""What a cell ends with: the values it defined (:class:`Quantities`) and
the tables it filled (:class:`QuantityTables`, :class:`Summary`)"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Sequence

from IPython.display import Latex

from .. import display as _package  # its settings are read where they're used, so a new value takes effect
from ..common import get_caller_namespace
from ..organization import ProcessTable, QuantityTable
from ..units import Quantity, Measurement
from . import IN_COLAB, _in_calculations, enable_mathjax_colab
from ._latex import to_latex, to_numeric
from .._showcalc import labels as _labels
from .._showcalc import unknowns as _unknowns

if TYPE_CHECKING:
    from ..organization import ColumnRange

class QuantityTables:
    """Display every `QuantityTable` found in a namespace"""

    def __init__(self, namespace: dict[str, Any] | None = None, show: bool = False, **kwargs: Any) -> None:
        """
        :param namespace: namespace to scan for `QuantityTable` instances (Default value = None, uses the caller's namespace)
        :param show: display each table immediately, rather than only building `self.output_string` (Default value = False)
        :param **kwargs:
        """
        import kilojoule

        self.namespace = get_caller_namespace() if namespace is None else namespace

        self.output_string = ""
        tables = [(k, v) for k, v in self.namespace.items()
                  if not k.startswith("_") and isinstance(v, QuantityTable)]
        # kj.states and kj.processes even when the namespace doesn't hold
        # them (it has only `import kilojoule as kj`, or it uses the name
        # `states` for something else), sorted as if they were named so
        found = {id(v) for _, v in tables}
        for name, table in (("states", kilojoule.states), ("processes", kilojoule.processes)):
            if id(table) not in found:
                tables.append((name, table))
        # states before processes; a table with nothing in it isn't shown
        tables.sort(key=lambda item: (isinstance(item[1], ProcessTable), item[0]))
        for _, v in tables:
            if not len(v):
                continue
            self.output_string += v.display(show=show)

    def __str__(self):
        """Concatenated display output of every table found"""
        return self.output_string


class Quantities:
    """Display Quantities in namespace

    If a list of variables is provided, display the specified
    variables.  Otherwise display all variables with units.
    """

    def __init__(
        self,
        variables: ColumnRange | list[str] | None = None,
        n_col: int = 3,
        style: str | None = None,
        namespace: dict[str, Any] | None = None,
        show: bool = False,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        :param variables: names of the variables to display, and a
            column's ranges (``h[1:4]``) for its entries (Default value =
            None, displays every `Quantity`/`Measurement` found in `namespace`)
        :param n_col: number of `symbol = value` entries per row (Default value = 3)
        :param style: one of "box"/"boxed"/"sol"/"solution" to box each value, or `None` for no boxing (Default value = None)
        :param namespace: namespace to look variables up in (Default value = None, uses the caller's namespace)
        :param show: display the assembled LaTeX immediately (Default value = False)
        :param verbose: print debug information (Default value = False)
        :param **kwargs: passed through to :meth:`add_variable` for each variable
        """
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.verbose = verbose
        self.style = style
        self.n = 1
        self.n_col = n_col
        self.entries = []  # (symbol, value) LaTeX pairs, for the rubric
        self.names = []  # the variables named, whose values a rubric item records
        self.latex_string = f"{_package.math_delim_begin}\\begin{{{_package.math_latex_environment}}}{{ "
        if variables is not None:
            # a column's range, h[1:4], gives its entries' names
            from ..organization import entry_names

            for variable in entry_names(variables, self.namespace):
                self.add_variable(variable, **kwargs)
                self.names.append(variable)
        else:
            for k, v in sorted(self.namespace.items()):
                if not k.startswith("_"):
                    try:
                        if isinstance(v, Quantity) or isinstance(v, Measurement):
                            self.add_variable(k, **kwargs)
                    except TypeError:
                        pass
        self.latex_string += f" }}\\end{{{_package.math_latex_environment}}}{_package.math_delim_end}"
        # Remove an empty last row: a row break `\\`, then an empty group
        # `{ }` (spaces allowed around and inside it), right before
        # `\end{align}`. It's left when the entries fill the last row
        # exactly. In the pattern, `\\\\` is the two backslashes of `\\`.
        self.latex_string = re.sub(
            r"\\\\\s*{\s*}\s*\\end{" + _package.math_latex_environment + r"}",
            r"\\end{" + _package.math_latex_environment + r"}",
            self.latex_string,
        )
        self.latex_string = _labels.numbered(self.latex_string)
        self.latex = Latex(self.latex_string)
        if show:
            if IN_COLAB:
                enable_mathjax_colab()
            _package.display(self.latex)

    def add_variable(self, variable: str, **kwargs: Any) -> None:
        """Append one `symbol = value` entry to `self.latex_string`, wrapping
        to a new row every `self.n_col` entries

        :param variable: name of the variable to look up and render
        :param **kwargs: currently unused
        """
        symbol = to_latex(
            variable, namespace=self.namespace, verbose=self.verbose, check_italics=True
        )
        value = to_numeric(variable, self.namespace)
        held = self.namespace.get(variable) if isinstance(variable, str) else None
        if held is not None and _unknowns.is_unknown(held):
            # Q = Unknown("kJ"): the name marked as an unknown, equal to a ?
            symbol = _unknowns.styled(symbol.strip(), held)
        self.entries.append((symbol, value))
        boxed_styles = ["box", "boxed", "sol", "solution"]
        if self.style in boxed_styles:
            # the pair, whole, in a box from the alignment point, as
            # `_showcalc.equations.boxed_row` boxes an equation (KaTeX,
            # which draws a notebook's math in VS Code, hasn't mathtools'
            # `\Aboxed`); the empty cell keeps the columns of `n_col`
            self.latex_string += r" }&{ \boxed{ " + symbol + " = " + value + " }"
        else:
            self.latex_string += symbol + r" }&={ " + value
        if self.n < self.n_col:
            self.latex_string += r" }&{ "
            self.n += 1
        else:
            self.latex_string += r" }\\{ "
            self.n = 1

    def __str__(self):
        """The assembled LaTeX `align` block source"""
        return self.latex_string

    def rubric_math(self) -> str:
        """The entries as the body of an ``aligned`` block for a rubric, in
        the same `n_col` layout but without boxes

        :returns: rows of ``symbol &= value`` pairs, or ``""`` if empty
        """
        rows = []
        for start in range(0, len(self.entries), self.n_col):
            chunk = self.entries[start : start + self.n_col]
            rows.append(" & ".join(f"{symbol} &= {value}" for symbol, value in chunk))
        return " \\\\ ".join(rows)


class Summary:
    """List the notebook's values, and show its states and processes
    tables::

        kj.Summary();                           # every value, then the tables
        kj.Summary(["T_2", "Qdot"], style="box")
        kj.Summary(h[1:4], n_col=4)

    In a plain cell, end the line with a semicolon, so the notebook
    doesn't also print what the call returns.

    :param variables: the values to list: their names as text, or a range
        of a column, such as ``h[1:4]`` (default: every value the
        notebook has, and its tables)
    :param n_col: how many values go on a row (default: 1 for the values
        you name, 3 for all of them)
    :param namespace: where to find the values (default: the notebook)
    :param style: ``"box"`` boxes each value, as for an answer
    :param show: whether to show it now (default: yes, except in a
        ``%%kilojoule`` cell, which shows it in its own output)
    :param verbose: ``True`` prints debugging information
    :param **kwargs: when `variables` isn't given, options passed on to
        each table's ``display()``
    """

    def __init__(
        self,
        variables: Sequence[str] | ColumnRange | None = None,
        n_col: int | None = None,
        namespace: dict | None = None,
        style: str | None = None,
        show: bool | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        if show is None:
            show = not _in_calculations.get()
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.verbose = verbose
        if variables is not None:
            if n_col is None:
                n_col = 1
            self.quantities = Quantities(
                variables, n_col=n_col, namespace=self.namespace, style=style, show=show
            )
            self.state_tables = None
        else:
            if n_col is None:
                n_col = 3
            self.quantities = Quantities(
                namespace=self.namespace, n_col=n_col, show=show, **kwargs
            )
            self.state_tables = QuantityTables(
                namespace=self.namespace, show=show, **kwargs
            )

    def __str__(self):
        """Concatenated LaTeX/display output of the quantities and (if any) state tables"""
        output_string = ""
        if self.quantities:
            output_string += "\n" + str(self.quantities)
        if self.state_tables:
            output_string += "\n" + str(self.state_tables)
        return output_string

    def rubric_math(self) -> str:
        """The quantities as the body of an ``aligned`` block for a rubric
        (see :meth:`Quantities.rubric_math`); state tables aren't included"""
        return self.quantities.rubric_math() if self.quantities else ""
