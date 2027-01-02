"""The key of an assignment whose copies differ

``<name>-Key.pdf`` is for the graders: a page for each problem and
version dealt, with its given values and the answers of its rubric's
items, then a list of the copies with what each was dealt. With
``versions: unique`` it starts with tables of every copy's values and
answers, a row a copy. It has the answers and no names. A problem's values come from its varied givens, and
its answers from the answers file the build writes
(``<name>-Answers.toml``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

from .._uncertainty import _digits
from ._dealt import Deal

if TYPE_CHECKING:
    from ._assignment import Problem

_PREAMBLE = r"""% Written by kilojoule.build_assignment; changes are lost when it's built again.
\documentclass[11pt]{article}
\usepackage{iftex}
\ifPDFTeX\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}\usepackage{textcomp}\fi
\usepackage[margin=0.9in]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,array,multicol,pdflscape}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\IfFileExists{cancel.sty}{\usepackage{cancel}}{}
\setlength{\parindent}{0pt}
\begin{document}"""


def _escaped(text: str) -> str:
    """Plain text as LaTeX"""
    for char, latex in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                        ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde "),
                        ("^", r"\textasciicircum ")):
        text = text.replace(char, latex) if char != "\\" else text.replace("\\", "\0")
    return text.replace("\0", r"\textbackslash ")


def _quantity(value) -> str:
    """An answer's value as LaTeX, in the units its solution shows, to 4
    significant figures"""
    import numpy as np

    from ..display._records import value_record
    from ._worksheet import _units_latex

    record = value_record(value)
    if record is None:
        return _escaped(str(value))
    units = record.get("units") or ""
    magnitude = np.asarray(getattr(value, "magnitude", value), dtype=float)
    if magnitude.ndim == 0:
        text = _figures(float(magnitude))
    else:
        flat = [_figures(float(x)) for x in magnitude.flat]
        text = "[" + ",\\ ".join(flat[:4]) + (",\\ \\ldots" if len(flat) > 4 else "") + "]"
    return f"${text}{f'\\ {_units_latex(units)}' if units else ''}$"


def _figures(x: float) -> str:
    """A number to 4 significant figures, as LaTeX"""
    text = _digits.as_text(x, 4)
    mantissa, e, exponent = text.partition("e")
    return f"{mantissa}\\times 10^{{{int(exponent)}}}" if e else text


def _given(value: str, units: str) -> str:
    """A given's value and units as LaTeX"""
    from ._worksheet import _units_latex

    try:
        float(value)
    except ValueError:
        return _escaped(value)
    return f"${value}{f'\\ {_units_latex(units)}' if units else ''}$"


def _values_table(values: Dict[str, tuple]) -> List[str]:
    from ._worksheet import _target_latex

    rows = [f"${_target_latex(name)}$ & {_given(*value)}\\\\" for name, value in values.items()]
    return ["\\subsection*{Given values}", "\\begin{tabular}{@{}l l@{}}", "\\toprule", *rows, "\\bottomrule",
            "\\end{tabular}"]


def _answers_table(items: Dict[str, dict]) -> List[str]:
    """The rubric's items with values: the answers asked for in bold type"""
    from ..rubric._notebook import fmt_points
    from ._worksheet import _target_latex

    rows = []
    for item, entry in items.items():
        for k, (target, value) in enumerate(entry["values"].items()):
            shown = _quantity(value)
            symbol = f"${_target_latex(target)}$"
            if target in entry["find"]:
                symbol, shown = f"\\boldmath{symbol}", f"\\boldmath{shown}"
            part = f"({item.split('.')[0]})" if "." in item else ""
            rows.append(f"{part if k == 0 else ''} & {_escaped(item) if k == 0 else ''} & {symbol} & {shown} & "
                        f"{fmt_points(entry['points']) if k == 0 and entry['points'] is not None else ''}\\\\")
    return ["\\subsection*{Answers}", "Bold: the answers the problem asks for.", "",
            "\\begin{longtable}{@{}l l l l r@{}}", "\\toprule", "Part & Item & & Value & Points\\\\", "\\midrule",
            "\\endhead", *rows, "\\bottomrule", "\\end{longtable}"]


def _found(choice) -> Dict[str, object]:
    """The ``find`` answers a version's solution saved, for one whose
    rubric's items have no values"""
    import json

    import numpy as np

    from ..rubric._answers import find_answers
    from ..units import Quantity

    if choice.notebook is None or not choice.notebook.is_file():
        return {}
    found = {}
    for target, record in find_answers(json.loads(choice.notebook.read_bytes().decode("utf-8"))).items():
        value = Quantity(np.asarray(record["base"], dtype=float), record.get("base_units") or "")
        try:
            found[target] = value.to(record.get("units") or "")
        except Exception:
            found[target] = value  # units it can't be shown in: its base units
    return found


def _found_table(found: Dict[str, object]) -> List[str]:
    from ._worksheet import _target_latex

    rows = [f"${_target_latex(target)}$ & {_quantity(value)}\\\\" for target, value in found.items()]
    return ["\\subsection*{Answers}", "The answers the problem asks for. Its rubric's items have no values.", "",
            "\\begin{longtable}{@{}l l@{}}", "\\toprule", *rows, "\\bottomrule", "\\end{longtable}"]


#: the most columns a table of the copies' values has, after the copy's number
_COLUMNS = 7


def _answers(choice) -> Dict[str, object]:
    """The answers a choice asks for, or with none marked, its rubric
    items' values"""
    from ..rubric._answers import read_answers

    items = {}
    if choice.answers is not None and choice.answers.is_file():
        items = read_answers(choice.answers)
    asked = {t: v for e in items.values() for t, v in e["values"].items() if t in e["find"]}
    return asked or _found(choice) or {t: v for e in items.values() for t, v in e["values"].items()}


def _copies_tables(title: str, deal: Deal, problems, numbers: List[str]) -> tuple:
    """For a unique assignment, each problem's values and answers, a row
    a copy in the order of the copies' numbers

    :returns: ``(LaTeX lines, warnings)``: a line for each problem with
        answers that several copies share, though their givens differ
    """
    from ._worksheet import _inline_latex, _target_latex

    of, lines, warnings = {p.choice: p for p in problems}, [], []
    for slot in deal.slots:
        for option in slot.options:
            rows = [(number, hand.choices[slot.number - 1]) for number, hand in zip(numbers, deal.hands)
                    if hand.choices[slot.number - 1].entry == option.entry]
            if not rows or not option.varied or option.source is None:
                continue
            name = f"Problem {slot.number}: {_inline_latex(of[rows[0][1]].title)}"
            values = {number: of[c].values for number, c in rows}
            answers = {number: _answers(c) for number, c in rows}
            warnings += _repeated(f"P{slot.number}, {option.id or option.name}", answers)
            for heading, found in (("Given values", values), ("Answers", answers)):
                columns = list(dict.fromkeys(name for number in found for name in found[number]))
                for k in range(0, len(columns), _COLUMNS):
                    some = columns[k:k + _COLUMNS]
                    lines += [f"\\subsection*{{{name}: {heading.lower()}}}", "\\small",
                              f"\\begin{{longtable}}{{@{{}}l{' l' * len(some)}@{{}}}}", "\\toprule",
                              "Copy & " + " & ".join(f"${_target_latex(c)}$" for c in some) + "\\\\", "\\midrule",
                              "\\endhead"]
                    for number, _ in sorted(rows):
                        shown = [_given(*found[number][c]) if heading == "Given values" else _quantity(found[number][c])
                                 if c in found[number] else "" for c in some]
                        lines.append(f"\\textbf{{{number}}} & " + " & ".join(shown) + "\\\\")
                    lines += ["\\bottomrule", "\\end{longtable}", "\\normalsize"]
    if not lines:
        return [], []
    return ["\\begin{landscape}", f"{{\\small {_inline_latex(title)}: key, for graders only}}\\par",
            "\\section*{Every copy's values and answers}", *lines, "\\end{landscape}", "\\clearpage"], warnings


def _repeated(name: str, answers: Dict[str, Dict[str, object]]) -> List[str]:
    """A line if copies share an answer, to 4 figures, that a varied given
    doesn't change (a mass that cancels, say)"""
    found = {}
    for target in dict.fromkeys(t for values in answers.values() for t in values):
        shown = [_quantity(values[target]) for values in answers.values() if target in values]
        if len(set(shown)) < len(shown):
            found[target] = f"{target} ({len(set(shown))} different on {len(shown)} copies)"
    if not found:
        return []
    return [f"{name}: no two copies have the same givens, but some have the same answer for "
            f"{', '.join(found.values())}"]


def key_latex(title: str, deal: Deal, problems: list[Problem], numbers: List[str]) -> tuple:
    """``(LaTeX, warnings)``: the key's document

    :param problems: a :class:`~kilojoule.assignments.Problem` for each
        problem and version dealt
    :param numbers: the copies' numbers, in printing order
    """
    from ..rubric._answers import read_answers
    from ._worksheet import _inline_latex

    lines, warnings = [_PREAMBLE], []
    if deal.unique and numbers:
        tables, more = _copies_tables(title, deal, problems, numbers)
        lines += tables
        warnings += more
    for k, problem in enumerate(problems):
        choice = problem.choice
        having = [number for number, hand in zip(numbers, deal.hands) if choice in hand.choices]
        about = [part for part in (
            f"Version {choice.version}" if choice.varied else "", choice.id,
            f"copy {having[0]}" if deal.unique and len(having) == 1 else
            f"{len(having)} of {len(deal.hands)} copies" if numbers else "")
            if part]
        lines += ["\\clearpage" if k else "", f"{{\\small {_inline_latex(title)}: key, for graders only}}\\par\\medskip",
                  f"{{\\Large\\bfseries Problem {problem.number}: {_inline_latex(problem.title)}\\par}}",
                  f"\\medskip {{\\large {_escaped(', '.join(about))}\\par}}"]
        if problem.values:
            lines += _values_table(problem.values)
        items = {}
        if choice.answers is not None and choice.answers.is_file():
            items = read_answers(choice.answers)
        found = _found(choice) if not any(entry["values"] for entry in items.values()) else {}
        if found:
            lines += _found_table(found)
        elif any(entry["values"] for entry in items.values()):
            lines += _answers_table(items)
        else:
            lines += ["\\subsection*{Answers}", "None recorded: see its rubric."]
            if choice.source is not None:
                warnings.append(f"{deal.name(choice)}: the key has no answers: mark the solution's lines with "
                                "points or find, run and save it, and build again")
    if numbers:
        lines += ["\\clearpage", "\\section*{Copies}", "\\begin{multicols}{2}"]
        for number, hand in zip(numbers, deal.hands):
            has = ", ".join(c.label for c in hand.choices if c.varied or len(deal.slots[c.number - 1].options) > 1)
            lines.append(f"\\textbf{{{number}}}\\quad " + (f"{hand.version}\\quad " if hand.version else "")
                         + f"{{\\small {_escaped(has)}}}\\par")
        lines.append("\\end{multicols}")
    return "\n".join(lines + ["\\end{document}", ""]), warnings


def write_key(tex: Path, title: str, deal: Deal, problems: list[Problem], numbers: List[str], pdf: bool = True,
              engine: Optional[str] = None) -> tuple:
    """Write the key, ``<name>-Key.tex``, and compile it

    :returns: ``(path, warnings)``: the PDF, or the ``.tex`` without one
    """
    latex, warnings = key_latex(title, deal, problems, numbers)
    tex.write_text(latex, encoding="utf-8", newline="\n")
    if not pdf:
        return tex, warnings
    from ..export._pdf import compile_latex, pick_latex_engine

    try:
        out = compile_latex(tex, pick_latex_engine(engine), passes=2)
    except RuntimeError as e:
        return tex, warnings + [f"the key wasn't compiled: {e}"]
    for suffix in (".aux", ".log", ".out"):
        tex.with_suffix(suffix).unlink(missing_ok=True)
    return out, warnings
