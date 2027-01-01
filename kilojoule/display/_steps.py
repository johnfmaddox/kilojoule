"""A tool's steps: the lines of a ``%%kilojoule`` cell that do by hand what
a tool such as :class:`kilojoule.exchangers.HeatExchanger` did, shown as
such a cell shows them (:class:`Steps`)"""

from __future__ import annotations

from typing import Any

from .. import _markers
from .._showcalc import notes as _notes
from ._calculations import Calculations


class _Lines(Calculations):
    """The lines run and composed, and not displayed: what they show is
    read from `cell_output`. They show the stages `stages` names, when
    it's given"""

    def __init__(self, stages: _markers.Shown | None, **options: Any) -> None:
        self._stages = stages
        super().__init__(**options)

    def _cell_shown(self) -> _markers.Shown:
        return self._stages or super()._cell_shown()

    def _show(self) -> None:
        self.cell_output = self._compose()

    def _compose(self) -> str:
        outer = _notes.keeping()
        if outer is None:
            return super()._compose()
        # a line of a cell: its footnotes are listed at the end of that cell, with the cell's others
        outer.update(self._notes)
        return self._whole()


class Steps:
    """The steps of a tool's solution, as a ``%%kilojoule`` cell would
    show them

    A tool that shows its work writes the lines that do the same by hand,
    with the formula library's formulas, and the values they start from.
    Shown at the end of a notebook cell, or as a line of a ``%%kilojoule``
    cell, the lines appear as calculations do: each with its equation in
    symbols, its numbers and its result, as the show letters say.

    :param source: the lines, as a ``%%kilojoule`` cell's
    :param given: the names the lines start from, and their values
    """

    def __init__(self, source: str, given: dict[str, Any]) -> None:
        self.source = source.strip("\n")
        self.given = dict(given)
        #: every name's value once the lines have run, ``None`` before
        self.values = None

    def markdown(self, show: str | None = None) -> str:
        """The steps, as Markdown with LaTeX math

        :param show: the stages shown, as show letters (``"SNr"``, ``"sr"``,
            ``"r"``); ``None`` is as the ``display.show`` setting says
        :returns: what a ``%%kilojoule`` cell with these lines shows
        """
        stages = _markers.parse_show(show) if isinstance(show, str) else show
        import kilojoule

        namespace = {"kj": kilojoule, "Quantity": kilojoule.Quantity, **self.given}
        lines = _Lines(stages, namespace=namespace, input_string=self.source, execute=True)
        self.values = {name: value for name, value in namespace.items() if not name.startswith("_")}
        return lines.cell_output

    def _repr_markdown_(self) -> str:
        return self.markdown()

    def _kj_steps_(self, stages: _markers.Shown) -> str:
        """The steps as a line of a ``%%kilojoule`` cell shows them: with
        the stages that line shows"""
        return self.markdown(stages)

    def __repr__(self) -> str:
        return f"<Steps: {len(self.source.splitlines())} lines>"

    def __str__(self) -> str:
        return self.source
