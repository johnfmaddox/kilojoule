"""Versions of one problem (roadmap feature 22, D129-D132)

A **version** is one set of given values for a problem, named by a letter:
``A`` is the notebook as written, and ``B``, ``C`` ... are drawn.

- **Which givens vary** (D129): a marker on the line that sets one, in the
  line's units, or a ``[vary]`` table in ``problem.toml``::

      D = Quantity(25, 'mm')          #[vary=20..40 step=5]
      V = Quantity(15, 'm/s')         #[vary=5,10,15,20]
      air = kj.realfluid.Properties('Air')   #[vary=Air,Nitrogen]

- **Drawing** (D131): a version's values come from a seed made of the
  problem's ID, its letter and a salt kept in the course folder
  (``.kilojoule-salt``, which isn't published), so the same version is
  drawn the same every time and can't be predicted from public files.
- **The copy** (D130): ``Versions/<letter>/<name>.ipynb``, the source with
  the drawn values written into the given lines, and into the statement
  where ``<!--[given D]-->`` (Markdown) or ``%[given D]`` (raw LaTeX)
  follows a value. It's a problem folder of its own, which ``build``
  makes the student version, worksheet, rubric and solution of.
- **Checking a draw** (D132): each version is run headless, and drawn
  again (up to 20 tries) when it raises an error, a formula or property
  warns it's out of range, the solver leaves an answer unsolved, an
  answer isn't finite or breaks its sign, or a ``require`` line in
  ``problem.toml`` fails.

From a terminal::

    kilojoule assignments build FOLDER --version B
    kilojoule problems check HT-0142 --versions 30
    kilojoule problems salt FOLDER
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import random
import re
import secrets
import shutil
import tempfile
import threading
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..assignments._problem import ProblemBuild, ProblemFolder

#: where a problem's versions are made, in its folder
VERSIONS_FOLDER = "Versions"
#: what a version folder records about its draw
VERSION_FILE = "version.toml"
#: the salt's file, found in the problem's folder or a folder above it
SALT_FILE = ".kilojoule-salt"
#: how many draws a version gets before it fails (D132)
TRIES = 20
#: what the report cell prints its JSON after
_TAG = "KILOJOULE-VARY-REPORT "

#: the reasons a draw is rejected, in the order reports list them
CAUSES = {
    "error": "raised an error",
    "range": "a formula or property out of its range",
    "solver": "the solver didn't solve",
    "finite": "an answer isn't finite",
    "sign": "an answer breaks its sign",
    "require": "a require line failed",
}


class VaryError(ValueError):
    """A problem's varied givens can't be read, or a version can't be drawn"""


# ------------------------------------------------------------ values


@dataclass(frozen=True)
class Value:
    """A given's value in one version

    :ivar value: a number (``float``) or text
    :ivar text: as written in the code: ``"25"``, ``"0.35"``, ``"Air"``
    :ivar label: as written in the statement (a string given's label)
    """

    value: object
    text: str
    label: str = ""

    @property
    def shown(self) -> str:
        return self.label or self.text

    def same(self, other: "Value") -> bool:
        if isinstance(self.value, float) and isinstance(other.value, float):
            return math.isclose(self.value, other.value, rel_tol=1e-12, abs_tol=0.0)
        return self.value == other.value


def _decimals(text: str) -> int:
    """digits after the point in a number's text"""
    mantissa = text.strip().lower().split("e")[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _fixed(x: float, decimals: int) -> str:
    text = f"{x:.{max(decimals, 0)}f}"
    return text.lstrip("-") if float(text) == 0 else text


def _two_figures(x: float) -> str:
    """`x` rounded to 2 significant figures, as fixed-point text"""
    if x == 0:
        return "0"
    exponent = math.floor(math.log10(abs(x)))
    return _fixed(round(x, 1 - exponent), max(0, 1 - exponent))


def _number(text: str) -> Optional[float]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _literal_text(value) -> str:
    """A TOML value as code text"""
    if isinstance(value, bool):
        raise VaryError(f"{value!r}: a varied value is a number or text")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


# ------------------------------------------------------------- specs


@dataclass
class Spec:
    """How a given varies

    :ivar name: the given, as its line assigns it (``D``, ``T[1]``)
    :ivar kind: ``"range"`` or ``"list"``
    :ivar low, high: a range's ends, as written
    :ivar step: a range's step, as written, or ``""``
    :ivar values: a list's values, as written
    :ivar weights: a list's weights, or ``None`` for equal ones
    :ivar distribution: a range without a step: ``"uniform"`` or ``"log"``
    :ivar labels: a value's text -> how the statement writes it
    :ivar where: ``"marker"`` or ``"problem.toml"``
    """

    name: str
    kind: str
    low: str = ""
    high: str = ""
    step: str = ""
    values: Tuple[str, ...] = ()
    weights: Optional[Tuple[float, ...]] = None
    distribution: str = "uniform"
    labels: Dict[str, str] = field(default_factory=dict)
    where: str = "marker"

    @property
    def numeric(self) -> bool:
        return self.kind == "range" or all(_number(v) is not None for v in self.values)

    def choices(self) -> Optional[List[str]]:
        """The values it can take, as text, or ``None`` for a range drawn
        without a step"""
        if self.kind == "list":
            return list(self.values)
        if not self.step:
            return None
        low, high, step = float(self.low), float(self.high), float(self.step)
        decimals = max(_decimals(self.low), _decimals(self.step))
        count = int(math.floor((high - low) / step + 1e-9))
        return [_fixed(low + k * step, decimals) for k in range(count + 1)]

    def describe(self) -> str:
        if self.kind == "list":
            return ",".join(self.values)
        text = f"{self.low}..{self.high}"
        if self.step:
            text += f" step={self.step}"
        elif self.distribution != "uniform":
            text += f" ({self.distribution})"
        return text

    def draw(self, rng: random.Random) -> Value:
        choices = self.choices()
        if choices is not None:
            if self.weights:
                text = rng.choices(choices, weights=self.weights)[0]
            else:
                text = rng.choice(choices)
        else:
            low, high = float(self.low), float(self.high)
            if self.distribution == "log":
                x = math.exp(rng.uniform(math.log(low), math.log(high)))
            else:
                x = rng.uniform(low, high)
            text = _two_figures(x)
        return self.value(text)

    def value(self, text: str) -> Value:
        number = _number(text) if self.numeric else None
        return Value(number if number is not None else text, text, self.labels.get(text, ""))


def _check_range(name, low, high, step, where) -> Tuple[str, str, str]:
    lo, hi = _number(low), _number(high)
    if lo is None or hi is None:
        raise VaryError(f"{where}: {name}'s range {low}..{high} needs two numbers")
    if hi <= lo:
        raise VaryError(f"{where}: {name}'s range {low}..{high} runs downward: write the smaller end first")
    if step:
        st = _number(step)
        if st is None or st <= 0:
            raise VaryError(f"{where}: {name}'s step={step} isn't a positive number")
        if st > hi - lo:
            raise VaryError(f"{where}: {name}'s step={step} is wider than its range {low}..{high}")
    return low, high, step


def parse_marker_spec(name: str, vary: str, step: Optional[str], where: str = "marker") -> Spec:
    """A ``vary=`` marker's spec: ``20..40`` (with ``step``), ``5,10,15``
    or ``Air,Nitrogen``"""
    text = vary.strip()
    if ".." in text and "," not in text:
        low, _, high = text.partition("..")
        low, high, step = _check_range(name, low.strip(), high.strip(), (step or "").strip(), where)
        return Spec(name, "range", low=low, high=high, step=step, where=where)
    values = tuple(v.strip().strip("'\"") for v in text.split(","))
    if len(values) < 2 or any(not v for v in values):
        raise VaryError(f"{where}: {name}'s vary={vary} needs two values or more, as in vary=5,10,15")
    if step:
        raise VaryError(f"{where}: {name}'s step= goes with a range, as in vary=20..40 step=5")
    return Spec(name, "list", values=values, where=where)


def _toml_spec(name: str, entry, where: str) -> Spec:
    """A ``[vary]`` entry: ``"20..40 step=5"``, ``[5, 10]`` or a table"""
    if isinstance(entry, str):
        vary, _, rest = entry.strip().partition(" ")
        rest = rest.strip()
        step = None
        if rest:
            match = re.fullmatch(r"step\s*=\s*(\S+)", rest)
            if not match:
                raise VaryError(f"{where}: {name} = {entry!r}: write \"20..40 step=5\"")
            step = match.group(1)
        return parse_marker_spec(name, vary, step, where)
    if isinstance(entry, list):
        entry = {"values": entry}
    if not isinstance(entry, dict):
        raise VaryError(f"{where}: {name} is a range (\"20..40 step=5\"), a list of values or a table")
    known = {"range", "step", "values", "weights", "distribution", "labels"}
    extra = sorted(set(entry) - known)
    if extra:
        raise VaryError(f"{where}: {name} has {', '.join(extra)}: its keys are {', '.join(sorted(known))}")
    labels = entry.get("labels") or {}
    if not isinstance(labels, dict):
        raise VaryError(f"{where}: {name}'s labels is a table, as labels = {{ Nitrogen = \"nitrogen\" }}")
    labels = {_literal_text(k): str(v) for k, v in labels.items()}
    if "range" in entry:
        if "values" in entry:
            raise VaryError(f"{where}: {name} has both range and values: give one")
        span = entry["range"]
        if isinstance(span, str) and ".." in span:
            low, _, high = span.partition("..")
        elif isinstance(span, list) and len(span) == 2:
            low, high = (_literal_text(v) for v in span)
        else:
            raise VaryError(f"{where}: {name}'s range is \"20..40\" or [20, 40]")
        step = _literal_text(entry["step"]) if "step" in entry else ""
        low, high, step = _check_range(name, low.strip(), high.strip(), step, where)
        distribution = str(entry.get("distribution", "uniform")).lower()
        if distribution not in ("uniform", "log"):
            raise VaryError(f"{where}: {name}'s distribution is \"uniform\" or \"log\"")
        if distribution == "log" and step:
            raise VaryError(f"{where}: {name}: distribution = \"log\" goes with a range without a step")
        if distribution == "log" and float(low) <= 0:
            raise VaryError(f"{where}: {name}: distribution = \"log\" needs a range above 0")
        if "weights" in entry:
            raise VaryError(f"{where}: {name}'s weights go with values, not a range")
        return Spec(name, "range", low=low, high=high, step=step, distribution=distribution, labels=labels,
                    where=where)
    values = entry.get("values")
    if not isinstance(values, list) or len(values) < 2:
        raise VaryError(f"{where}: {name} needs a range or two values or more")
    if "step" in entry or "distribution" in entry:
        raise VaryError(f"{where}: {name}'s step and distribution go with a range")
    texts = tuple(_literal_text(v) for v in values)
    weights = _weights(entry.get("weights"), len(texts), f"{where}: {name}")
    return Spec(name, "list", values=texts, weights=weights, labels=labels, where=where)


def _weights(weights, count, where) -> Optional[Tuple[float, ...]]:
    if weights is None:
        return None
    if (not isinstance(weights, list) or len(weights) != count
            or not all(isinstance(w, (int, float)) and not isinstance(w, bool) and w >= 0 for w in weights)
            or not any(weights)):
        raise VaryError(f"{where}: weights is a list of {count} numbers, not all 0")
    return tuple(float(w) for w in weights)


@dataclass
class ValueSet:
    """Givens whose values go together (``[[vary.sets]]``): a material
    and its emissivity

    :ivar names: the givens
    :ivar rows: each row's values, as written
    :ivar weights: each row's weight, or ``None`` for equal ones
    :ivar labels: a value's text -> how the statement writes it
    """

    names: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    weights: Optional[Tuple[float, ...]] = None
    labels: Dict[str, str] = field(default_factory=dict)

    def draw(self, rng: random.Random) -> Dict[str, Value]:
        row = rng.choices(self.rows, weights=self.weights)[0] if self.weights else rng.choice(self.rows)
        return {n: self.value(n, text) for n, text in zip(self.names, row)}

    def value(self, name: str, text: str) -> Value:
        column = self.names.index(name)
        numeric = all(_number(r[column]) is not None for r in self.rows)
        number = _number(text) if numeric else None
        return Value(number if number is not None else text, text, self.labels.get(text, ""))

    def describe(self) -> str:
        return " | ".join(",".join(r) for r in self.rows)


def _read_sets(entries, where) -> List[ValueSet]:
    if not isinstance(entries, list):
        raise VaryError(f"{where}: [[vary.sets]] is a list of tables")
    sets = []
    for i, entry in enumerate(entries, 1):
        here = f"{where}: [[vary.sets]] {i}"
        if not isinstance(entry, dict):
            raise VaryError(f"{here} isn't a table")
        names, rows = entry.get("names"), entry.get("values")
        if not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) for n in names):
            raise VaryError(f"{here}: names lists two givens or more, as names = [\"material\", \"epsilon\"]")
        if not isinstance(rows, list) or len(rows) < 2 or not all(
                isinstance(r, list) and len(r) == len(names) for r in rows):
            raise VaryError(f"{here}: values lists two rows or more, each with {len(names)} values")
        extra = sorted(set(entry) - {"names", "values", "weights", "labels"})
        if extra:
            raise VaryError(f"{here} has {', '.join(extra)}: its keys are names, values, weights and labels")
        labels = entry.get("labels") or {}
        sets.append(ValueSet(tuple(names), tuple(tuple(_literal_text(v) for v in r) for r in rows),
                             _weights(entry.get("weights"), len(rows), here),
                             {_literal_text(k): str(v) for k, v in labels.items()}))
    return sets


# ------------------------------------------------------------ givens


@dataclass
class Given:
    """A varied given's line in the source

    :ivar name: what the line assigns
    :ivar cell: the code cell's index
    :ivar row: the line's index in the cell
    :ivar start, end: the literal's columns in the line
    :ivar a: its value as written (version A)
    :ivar quote: a string literal's quote, or ``""`` for a number
    :ivar spec: how it varies, or ``None`` for a member of a set
    :ivar marker: the marker comment's columns in the line, to take
        ``vary=``/``step=`` out of the copy, or ``None``
    """

    name: str
    cell: int
    row: int
    start: int
    end: int
    a: Value
    quote: str = ""
    spec: Optional[Spec] = None
    marker: Optional[Tuple[int, int]] = None


def _source(cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _set_source(cell, text: str):
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell.get("source"), list) else text


def _comments(source: str):
    """``(row, col, text)`` for each comment of a cell (rows from 0)"""
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                found.append((tok.start[0] - 1, tok.start[1], tok.string[1:]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for i, line in enumerate(source.split("\n")):
            if line.lstrip().startswith("#"):
                found.append((i, line.index("#"), line.strip()[1:]))
    return found


def _chars(text: str, offset: int) -> int:
    """a UTF-8 byte offset into `text` (as :mod:`ast` gives them) as a
    character offset"""
    return len(text.encode("utf-8")[:offset].decode("utf-8", errors="ignore"))


def _assignment(code: str):
    """``(name, node, indent)`` for a line that assigns one name, or
    ``None``"""
    stripped = code.strip()
    if not stripped:
        return None
    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        return None
    if len(tree.body) != 1:
        return None
    stmt = tree.body[0]
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target, value = stmt.targets[0], stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        target, value = stmt.target, stmt.value
    else:
        return None
    if not isinstance(target, (ast.Name, ast.Subscript, ast.Attribute)):
        return None  # x, y = 1, 2 sets two
    return ast.unparse(target), value, stripped, len(code) - len(code.lstrip())


def _literals(value, stripped: str, indent: int):
    """``(numbers, strings)``: a line's number and string literals, as
    ``(start, end, text, value)`` with columns in the line"""
    numbers, strings, inside = [], [], set()
    for node in ast.walk(value):
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
                and not isinstance(node.operand.value, bool)):
            inside.add(id(node.operand))
            sign = -1 if isinstance(node.op, ast.USub) else 1
            numbers.append((node, sign * node.operand.value))
    for node in ast.walk(value):
        if isinstance(node, ast.Constant) and id(node) not in inside:
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                numbers.append((node, node.value))
            elif isinstance(node.value, str):
                strings.append((node, node.value))

    def where(node, v):
        start = indent + _chars(stripped, node.col_offset)
        end = indent + _chars(stripped, node.end_col_offset)
        return start, end, v

    return ([where(n, v) for n, v in numbers if n.lineno == n.end_lineno == 1],
            [where(n, v) for n, v in strings if n.lineno == n.end_lineno == 1])


def _given(name, cell, row, line, code, value, stripped, indent, spec, marker, where) -> Given:
    numbers, strings = _literals(value, stripped, indent)
    numeric = spec.numeric if spec is not None else None
    if numeric is None:  # a member of a set: what the line has
        numeric = bool(numbers) and not (strings and len(numbers) != 1)
    if numeric:
        if len(numbers) != 1:
            raise VaryError(f"{where}: {name}'s line has {len(numbers) or 'no'} number"
                            f"{'s' * (len(numbers) != 1)}; a varied given's line has one: {line.strip()}")
        start, end, v = numbers[0]
        text = line[start:end].replace(" ", "")
        return Given(name, cell, row, start, end, Value(float(v), text), "", spec, marker)
    candidates = strings
    if len(strings) > 1 and spec is not None:
        wanted = {s.lower() for s in spec.values}
        candidates = [s for s in strings if s[2].lower() in wanted]
    if len(candidates) != 1:
        raise VaryError(f"{where}: {name}'s line needs one text value to vary (it has {len(strings)}): "
                        f"{line.strip()}")
    start, end, v = candidates[0]
    literal = line[start:end]
    quote = literal[-1]
    if literal[0].lower() in "rbuf" or literal.startswith(quote * 3):
        raise VaryError(f"{where}: {name}'s text is a plain quoted string, as 'Air'")
    label = spec.labels.get(v, "") if spec is not None else ""
    return Given(name, cell, row, start, end, Value(v, v, label), quote, spec, marker)


def _code_lines(cells):
    """``(cell index, row, line, code part, comments on the line)`` for
    each line of each code cell"""
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = _source(cell)
        lines = source.split("\n")
        comments = {}
        for row, col, text in _comments(source):
            comments.setdefault(row, []).append((col, text))
        for row, line in enumerate(lines):
            if line.lstrip().startswith(("%", "!")):
                continue
            on_line = comments.get(row, [])
            code = line[: on_line[0][0]] if on_line else line
            yield index, row, line, code, on_line


@dataclass
class Plan:
    """A problem's varied givens: what its versions are drawn from

    :ivar id: the problem's ID (the seed's first part), or its notebook's
        name for a problem without a ``problem.toml``
    :ivar folder: the problem folder
    :ivar notebook: its source
    :ivar nb: the source's JSON
    :ivar raw: the source's text, for its JSON style
    :ivar givens: name -> :class:`Given`
    :ivar sets: :class:`ValueSet` s
    :ivar require: ``problem.toml``'s require lines
    :ivar salt: the salt, or ``""``
    :ivar salt_file: where it came from
    :ivar warnings: things to check
    """

    id: str
    folder: Path
    notebook: Path
    nb: dict
    raw: str
    givens: Dict[str, Given] = field(default_factory=dict)
    sets: List[ValueSet] = field(default_factory=list)
    require: Tuple[str, ...] = ()
    salt: str = ""
    salt_file: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)

    def version_a(self) -> Dict[str, Value]:
        return {name: g.a for name, g in self.givens.items()}

    def draw(self, letter: str, attempt: int = 0) -> Dict[str, Value]:
        """Version `letter`'s values, from try `attempt` (from 0)"""
        rng = random.Random(seed(self.id, letter, attempt, self.salt))
        values = {}
        for group in self.sets:
            values.update(group.draw(rng))
        for name in sorted(n for n, g in self.givens.items() if g.spec is not None):
            values[name] = self.givens[name].spec.draw(rng)
        return values

    def describe(self) -> List[str]:
        """a line for each varied given"""
        lines = []
        for name in sorted(n for n, g in self.givens.items() if g.spec is not None):
            g = self.givens[name]
            lines.append(f"{name} = {g.a.shown} (A), varied {g.spec.describe()} ({g.spec.where})")
        for group in self.sets:
            lines.append(f"{', '.join(group.names)} together: {group.describe()} (problem.toml)")
        return lines


def seed(pid: str, letter: str, attempt: int, salt: str) -> int:
    """A version's seed: the problem's ID, its letter, the try and the
    salt (D131)"""
    digest = hashlib.sha256(f"{pid}\x1f{letter}\x1f{attempt}\x1f{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def find_salt(folder: str | Path) -> Tuple[str, Optional[Path]]:
    """``(salt, file)``: the nearest ``.kilojoule-salt`` in `folder` or a
    folder above it, or ``("", None)``"""
    folder = Path(folder).resolve()
    for directory in (folder, *folder.parents):
        candidate = directory / SALT_FILE
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip(), candidate
    return "", None


def make_salt(folder: str | Path) -> Tuple[Path, bool]:
    """``(file, made)``: write a new salt in `folder`, unless the folder or
    one above it has one"""
    salt, found = find_salt(folder)
    if found is not None:
        return found, False
    path = Path(folder).resolve() / SALT_FILE
    path.write_text(secrets.token_hex(16) + "\n", encoding="utf-8", newline="\n")
    return path, True


def read_plan(problem: Path) -> Plan:
    """A problem's varied givens: its ``vary=`` markers and its
    ``problem.toml``'s ``[vary]`` and ``require``

    :param problem: the problem folder, or its source notebook
    :raises VaryError: if they can't be read, or it has none
    """
    from ..assignments._problem import find_problem
    from ..rubric._markers import parse_marker
    from ._bank import PROBLEM_FILE, read_problem

    found = find_problem(problem)
    raw = found.notebook.read_bytes().decode("utf-8")
    nb = json.loads(raw)
    toml_file = found.folder / PROBLEM_FILE
    pid, toml_vary, require, warnings = found.name, {}, (), []
    if toml_file.is_file():
        read, issues = read_problem(toml_file)
        if read is None:
            raise VaryError(f"{toml_file}: " + "; ".join(m for _, m in issues))
        pid, toml_vary, require = read.id, dict(read.vary), tuple(read.require)
    else:
        warnings.append(f"{found.folder.name} has no {PROBLEM_FILE}: its versions are drawn from its notebook's "
                        "name, so renaming it changes them")
    where_toml = f"{PROBLEM_FILE} [vary]"
    sets = _read_sets(toml_vary.pop("sets", []), PROBLEM_FILE)
    toml_specs = {name: _toml_spec(name, entry, where_toml) for name, entry in toml_vary.items()}
    in_sets = [n for s in sets for n in s.names]
    for name in set(in_sets):
        if in_sets.count(name) > 1:
            raise VaryError(f"{PROBLEM_FILE}: {name} is in two [[vary.sets]]")
        if name in toml_specs:
            raise VaryError(f"{PROBLEM_FILE}: {name} is both in [vary] and in [[vary.sets]]: give it once")

    plan = Plan(pid, found.folder, found.notebook, nb, raw, require=require, warnings=warnings)
    plan.sets = sets
    wanted = {**{n: toml_specs[n] for n in toml_specs}, **{n: None for n in in_sets}}
    cells = nb.get("cells", [])
    assigned = {}  # name -> first (cell, row) assigning it, for problem.toml givens
    for index, row, line, code, comments in _code_lines(cells):
        here = f"cell {index + 1}, line {row + 1}"
        marker_spec = None
        for col, text in comments:
            mk = parse_marker(text)
            if mk is None or mk.vary is None:
                continue
            assignment = _assignment(code)
            if assignment is None:
                raise VaryError(f"{here}: vary= goes on a line that sets one given, as "
                                f"D = Quantity(25, 'mm')  #[vary=20..40 step=5]: {line.strip()}")
            name = assignment[0]
            if name in wanted:
                raise VaryError(f"{name} is varied both by its marker ({here}) and in {PROBLEM_FILE}: give it once")
            if name in plan.givens:
                raise VaryError(f"{here}: {name} is varied twice")
            marker_spec = parse_marker_spec(name, mk.vary, mk.step, here)
            plan.givens[name] = _given(name, index, row, line, code, *assignment[1:], marker_spec,
                                       (col, len(line)), here)
            break
        if marker_spec is None and wanted:
            assignment = _assignment(code)
            if assignment is not None and assignment[0] in wanted:
                assigned.setdefault(assignment[0], []).append((index, row, line, code, assignment))
    for name, spec in wanted.items():
        lines = assigned.get(name)
        if not lines:
            raise VaryError(f"{PROBLEM_FILE} varies {name}, but no line of the notebook sets it")
        with_literal = []
        for index, row, line, code, assignment in lines:
            here = f"cell {index + 1}, line {row + 1}"
            try:
                with_literal.append(_given(name, index, row, line, code, *assignment[1:], spec, None, here))
            except VaryError:
                continue
        if not with_literal:
            index, row, line, code, assignment = lines[0]
            _given(name, index, row, line, code, *assignment[1:], spec, None, f"cell {index + 1}, line {row + 1}")
        if len(with_literal) > 1:
            plan.warnings.append(f"{name} is set by {len(with_literal)} lines; the first is varied")
        plan.givens[name] = with_literal[0]
    for group in plan.sets:
        for name in group.names:
            column = group.names.index(name)
            given = plan.givens[name]
            numeric = all(_number(r[column]) is not None for r in group.rows)
            if numeric != (given.quote == ""):
                raise VaryError(f"{PROBLEM_FILE}: [[vary.sets]] gives {name} "
                                f"{'numbers' if numeric else 'text'}, but its line has "
                                f"{'text' if numeric else 'a number'}")
            if given.quote:
                given.a = Value(given.a.value, given.a.text, group.labels.get(given.a.text, ""))
    if not plan.givens:
        raise VaryError(f"{found.notebook.name} has no varied givens: mark one, as "
                        "D = Quantity(25, 'mm')  #[vary=20..40 step=5]")
    plan.salt, plan.salt_file = find_salt(found.folder)
    if plan.salt_file is None:
        plan.warnings.append(f"no {SALT_FILE} in {found.folder.name} or a folder above it, so anyone with the "
                             "notebook can draw the same versions: make one with kilojoule problems "
                             "salt FOLDER (in the course folder, not published)")
    return plan


def has_varied_givens(problem: Path) -> bool:
    """Whether a problem has varied givens: a ``vary=`` marker or a
    ``[vary]`` table

    :raises VaryError: if it has some, but they can't be read
    """
    from ..assignments._problem import find_problem
    from ._bank import PROBLEM_FILE

    found = find_problem(problem)
    toml_file = found.folder / PROBLEM_FILE
    if "vary=" not in found.notebook.read_text(encoding="utf-8") and not (
            toml_file.is_file() and re.search(r"^\s*\[\[?vary", toml_file.read_text(encoding="utf-8"), re.M)):
        return False
    try:
        read_plan(found.folder)
    except VaryError as e:
        if "has no varied givens" in str(e):
            return False
        raise
    return True


def version_state(problem: ProblemFolder, letter: str) -> str:
    """``"built"``, ``"missing"`` (not built) or ``"stale"`` (its source
    or a drawing it shows changed since it was drawn) for version `letter` of a problem (a
    :class:`~kilojoule.assignments.ProblemFolder`)"""
    folder = problem.folder / VERSIONS_FOLDER / letter
    if not (folder / problem.notebook.name).is_file():
        return "missing"
    record = read_record(folder)
    if record is None:
        return "missing"
    if record.get("source_sha256") != hashlib.sha256(problem.notebook.read_bytes()).hexdigest():
        return "stale"
    for name, digest in (record.get("figures") or {}).items():
        path = problem.folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return "stale"
    if record.get("figures_unfinished"):
        from ._figures import find_inkscape

        return "stale" if find_inkscape() else "built"  # they can be finished now
    return "built"


def read_record(folder: str | Path) -> Optional[dict]:
    """What a version folder's ``version.toml`` records, or ``None``"""
    import tomllib

    try:
        return tomllib.loads((Path(folder) / VERSION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def given_values(problem: Path, letter: str = "A", plan: Optional[Plan] = None) -> Dict[str, Tuple[str, str]]:
    """A version's varied givens, name -> ``(value, units)``: ``{"D":
    ("25", "mm")}``, a text given's label for its value, and ``""`` for
    units its line doesn't show

    :param problem: the problem folder, or its source notebook
    """
    plan = plan or read_plan(problem)
    drawn = {}
    if letter != "A":
        record = read_record(plan.folder / VERSIONS_FOLDER / letter) or {}
        drawn = record.get("values") or {}
    labels = {}
    for given in plan.givens.values():
        if given.spec is not None:
            labels[given.name] = given.spec.labels
    for group in plan.sets:
        for name in group.names:
            labels[name] = group.labels
    found = {}
    for name, given in sorted(plan.givens.items()):
        value = drawn.get(name, None)
        if value is None:
            shown = given.a.shown
        elif isinstance(value, str):
            shown = labels.get(name, {}).get(value, value)
        else:
            shown = f"{value:g}" if isinstance(value, float) else str(value)
        found[name] = (shown, "" if given.quote else _line_units(plan, given))
    return found


def _line_units(plan: Plan, given: Given) -> str:
    """The units a given's line gives its number: ``'mm'`` in
    ``Quantity(25, 'mm')``, or ``""``"""
    line = _source(plan.nb["cells"][given.cell]).split("\n")[given.row]
    after = re.match(r"\s*,\s*(?:units\s*=\s*)?(['\"])(?P<units>[^'\"]*)\1", line[given.end:])
    return after.group("units") if after else ""


# ----------------------------------------------------------- rewrite

_GIVEN_MD_RE = re.compile(r"<!--\s*\[given\s+(?P<name>.+?)\]\s*-->")
_GIVEN_TEX_RE = re.compile(r"(?<!\\)%\s*\[given\s+(?P<name>[^\]\n]+?(?:\][^\]\n]*?)*)\][ \t]*")
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.]?\d)")
_VARY_TOKEN_RE = re.compile(r"(?i)(?<=[\[\s,])(?:vary|step)=[^\s\]]*[ \t]*")


def _strip_vary(comment: str) -> str:
    """A marker comment (``#[3 vary=1..2] note``) without ``vary=`` and
    ``step=``; ``""`` if nothing is left"""
    match = re.match(r"(#\s*)\[(.*?)\](.*)$", comment, flags=re.S)
    if not match:
        return comment
    inner = _VARY_TOKEN_RE.sub("", "[" + match.group(2))[1:].strip().strip(",").strip()
    rest = match.group(3)
    if inner:
        return f"{match.group(1)}[{inner}]{rest}"
    return ("# " + rest.strip()) if rest.strip() else ""


def _replace_in(text: str, old: Value, new: Value, numeric: bool) -> Optional[str]:
    """`text` (a math span or a word) with `old`'s value written as
    `new`'s, or ``None`` if it doesn't hold it"""
    if numeric:
        for m in _NUMBER_RE.finditer(text):
            number = _number(m.group(0))
            if number is not None and math.isclose(number, old.value, rel_tol=1e-12, abs_tol=1e-300):
                return text[: m.start()] + new.shown + text[m.end():]
        return None
    for candidate in dict.fromkeys([old.shown, old.text]):
        at = text.find(candidate)
        if at >= 0:
            return text[:at] + new.shown + text[at + len(candidate):]
    return None


def _before(text: str, end: int):
    """``(start, span)``: the ``$…$`` span or word ending at `end` (spaces
    before `end` skipped)"""
    stop = end
    while stop > 0 and text[stop - 1] in " \t":
        stop -= 1
    if stop >= 2 and text[stop - 2: stop] == "$$":
        start = text.rfind("$$", 0, stop - 2)
        if start >= 0:
            return start, text[start:stop]
    if stop >= 1 and text[stop - 1] == "$":
        start = text.rfind("$", 0, stop - 1)
        while start > 0 and text[start - 1] == "\\":
            start = text.rfind("$", 0, start - 1)
        if start >= 0:
            return start, text[start:stop]
    start = stop
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in ">(":
        start -= 1
    return start, text[start:stop]


def _fill_statement(text: str, pattern, plan: Plan, values: Dict[str, Value], where: str, warnings) -> str:
    """A Markdown or raw cell's text with each marked value written as
    its version's"""
    out, last = [], 0
    for m in pattern.finditer(text):
        name = m.group("name").strip()
        given = plan.givens.get(name)
        if given is None:
            warnings.append(f"{where}: [given {name}]: {name} isn't a varied given")
            continue
        start, span = _before(text, m.start())
        if given.quote:  # text, whose label may be words: the label ending where the marker starts
            stop = len(text[: m.start()].rstrip(" \t"))
            for candidate in dict.fromkeys([given.a.shown, given.a.text]):
                if text[:stop].endswith(candidate):
                    start, span = stop - len(candidate), candidate
                    break
        if start < last:
            continue
        new = _replace_in(span, given.a, values[name], given.quote == "") if span else None
        if new is None:
            warnings.append(f"{where}: [given {name}] follows {span!r}, which doesn't hold version A's "
                            f"value {given.a.shown}")
            continue
        out.append(text[last:start])
        out.append(new)
        last = start + len(span)
    out.append(text[last:])
    return "".join(out)


def rewrite(plan: Plan, values: Dict[str, Value]) -> Tuple[dict, List[str]]:
    """``(notebook, warnings)``: the source's JSON with `values` written
    into its given lines and its marked statement values (D130)"""
    nb = json.loads(json.dumps(plan.nb))
    cells = nb.get("cells", [])
    warnings = []
    by_cell = {}
    for given in plan.givens.values():
        by_cell.setdefault(given.cell, []).append(given)
    for index, givens in by_cell.items():
        lines = _source(cells[index]).split("\n")
        for given in sorted(givens, key=lambda g: (g.row, -g.start)):
            line = lines[given.row]
            value = values[given.name]
            if given.quote:
                q = given.quote
                literal = q + value.text.replace("\\", "\\\\").replace(q, "\\" + q) + q
            else:
                literal = value.text
            comment = ""
            if given.marker is not None:
                comment = _strip_vary(line[given.marker[0]:])
                code = line[: given.marker[0]]
                line = (code if comment else code.rstrip()) + comment
            lines[given.row] = line[: given.start] + literal + line[given.end:]
        _set_source(cells[index], "\n".join(lines))
    for index, cell in enumerate(cells):
        kind = cell.get("cell_type")
        if kind not in ("markdown", "raw"):
            continue
        text = new = _source(cell)
        for pattern in ((_GIVEN_MD_RE, _GIVEN_TEX_RE) if kind == "raw" else (_GIVEN_MD_RE,)):
            new = _fill_statement(new, pattern, plan, values, f"cell {index + 1}", warnings)
        if new != text:
            _set_source(cell, new)
    warnings += _leftover(plan, nb, values)
    return nb, warnings


def _without_comments(text: str) -> str:
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    return re.sub(r"(?<!\\)%.*", " ", text)


def _shown_re(given) -> "re.Pattern":
    """Version A's value of a given, written in text"""
    if given.quote:
        return re.compile(r"(?<!\w)" + re.escape(given.a.shown) + r"(?!\w)")
    return re.compile(r"(?<![\w.])" + re.escape(given.a.text) + r"(?![\w]|\.\d)")


def _leftover(plan: Plan, nb: dict, values: Dict[str, Value]) -> List[str]:
    """Warnings for version A's values still in the Markdown and raw text
    of a version (a missing ``[given …]``, D130)"""
    found = []
    cells = nb.get("cells", [])
    for name, given in sorted(plan.givens.items()):
        if given.a.same(values[name]):
            continue
        pattern = _shown_re(given)
        where = [str(i + 1) for i, c in enumerate(cells) if c.get("cell_type") in ("markdown", "raw")
                 and pattern.search(_without_comments(_source(c)))]
        if where:
            found.append(f"{name}: version A's value {given.a.shown} is still in the text of cell"
                         f"{'s' * (len(where) > 1)} {', '.join(where)}: mark it <!--[given {name}]--> "
                         "if it's this given's")
    return found


# ------------------------------------------------------------- check


@dataclass
class RunResult:
    """What running a version found

    :ivar causes: cause -> what was found, for each rejection cause
        (:data:`CAUSES`)
    :ivar answers: each find answer's record, as the build saves it
    :ivar nb: the run notebook's JSON (the run's extra cells taken out)
    """

    causes: Dict[str, List[str]] = field(default_factory=dict)
    answers: Dict[str, dict] = field(default_factory=dict)
    nb: Optional[dict] = None

    @property
    def ok(self) -> bool:
        return not self.causes


#: run in the kernel before the notebook's cells: note range warnings
_WATCH_CODE = "__import__('kilojoule.problems._vary', fromlist=['watch']).watch()"
_REPORT_CODE = ("print(__import__('kilojoule.problems._vary', fromlist=['report']).report("
                "globals(), {targets!r}, {require!r}))")

_seen: List[str] = []


def watch() -> None:
    """In the kernel: note each formula range or property range warning
    from here on, even ones Python would show once, and each formula
    ``%%kilojoule`` shows "Outside its range" under"""
    import contextlib
    import warnings

    from ..common import OutOfRangeWarning
    from ..formulas import _formula
    from ..formulas._formula import FormulaRangeWarning

    _seen.clear()
    collect = _formula.range_notes

    @contextlib.contextmanager
    def range_notes():
        with collect() as collected:
            try:
                yield collected
            finally:
                _seen.extend(f"FormulaRangeWarning: {note.message}" for note in collected)

    if not getattr(collect, "_kilojoule_watched", False):
        range_notes._kilojoule_watched = True
        _formula.range_notes = range_notes
    original = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        if issubclass(category, (FormulaRangeWarning, OutOfRangeWarning)):
            _seen.append(f"{category.__name__}: {message}")
        return original(message, category, filename, lineno, file, line)

    warnings.showwarning = show
    warnings.simplefilter("always", FormulaRangeWarning)
    warnings.simplefilter("always", OutOfRangeWarning)


_REQUIRE_UNITS_RE = re.compile(
    r"(?<![\w.])(?P<number>\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)[ \t]+"
    r"(?P<units>[A-Za-z_]\w*(?:[ \t]*(?:\*\*|\*|/|\^)[ \t]*(?:[A-Za-z_]\w*|\d+))*)")


def _require_code(text: str, is_unit: Callable[[str], bool]) -> str:
    """A require line as Python: ``20 delta_degC`` becomes
    ``Quantity(20, 'delta_degC')``"""
    import keyword

    def replace(m):
        units = m.group("units")
        first = re.match(r"[A-Za-z_]\w*", units).group(0)
        if keyword.iskeyword(first) or not is_unit(units):
            return m.group(0)
        return f"Quantity({m.group('number')}, {units!r})"

    return _REQUIRE_UNITS_RE.sub(replace, text)


def _sign_issue(target: str, value) -> Optional[str]:
    """Why an answer breaks its kind's sign (an absolute temperature, a
    pressure or a mass that isn't positive, a quality outside 0 to 1), or
    ``None``"""
    import numpy as np

    from .._showcalc.solver import _TYPICAL
    from ..units import Quantity

    base = re.split(r"[\[(.]", target, maxsplit=1)[0]
    if base.lower().startswith("delta"):
        return None
    if isinstance(value, Quantity):
        if "delta" in str(value.units):
            return None
        try:
            magnitude = np.asarray(value.to_base_units().magnitude, dtype=float)
        except Exception:
            return None
        if base == "x" and value.dimensionless:
            return "a quality outside 0 to 1" if np.any((magnitude < 0) | (magnitude > 1)) else None
        typical = _TYPICAL.get(str(value.dimensionality))
        if typical is not None and typical[1] and np.any(magnitude <= 0):
            return f"{typical[2]} that isn't positive"
    return None


def report(namespace: dict[str, Any], targets: Sequence[str], require: Sequence[str]) -> str:
    """In the kernel, after the notebook's cells: a JSON line for
    :func:`run_version` with what's wrong with this version"""
    import numpy as np

    from .._showcalc import unknowns
    from ..units import Quantity

    out = {"range": list(dict.fromkeys(_seen)), "solver": [], "finite": [], "sign": [], "require": []}
    registry = unknowns._REGISTRIES.get(id(namespace))
    if registry is not None:
        out["solver"] += [str(note) for note in dict.fromkeys(str(n) for n in registry.failed.values())]
    for target in targets:
        try:
            value = eval(target, namespace)
        except Exception as error:
            out["solver"].append(f"{target}: not set ({type(error).__name__})")
            continue
        if unknowns.is_unknown(value) or unknowns.contains_unknown(value):
            out["solver"].append(f"{target}: not solved")
            continue
        magnitude = getattr(value, "magnitude", value)
        try:
            array = np.asarray(magnitude, dtype=float)
        except (TypeError, ValueError):
            continue
        if array.size and not np.all(np.isfinite(array)):
            out["finite"].append(f"{target} = {value}")
            continue
        issue = _sign_issue(target, value)
        if issue:
            out["sign"].append(f"{target} = {value}: {issue}")

    def is_unit(text):
        try:
            Quantity(1, text)
            return True
        except Exception:
            return False

    scope = dict(namespace)
    scope.setdefault("Quantity", Quantity)
    for line in require:
        try:
            result = eval(_require_code(line, is_unit), scope)
            passed = bool(np.all(np.asarray(getattr(result, "magnitude", result))))
        except Exception as error:
            out["require"].append(f"{line}: {type(error).__name__}: {error}")
            continue
        if not passed:
            out["require"].append(line)
    return _TAG + json.dumps(out)


def _errors(nb: dict) -> Dict[Tuple[int, str], str]:
    """(cell, error name) -> the error, for each error output"""
    found = {}
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                found[(i, out.get("ename", ""))] = f"cell {i + 1}: {out.get('ename')}: {out.get('evalue', '')}"
    return found


def run_version(notebook: str | Path, plan: Plan, kernel_name: str | None = None, timeout: int = 600) -> RunResult:
    """Run a version's notebook from the top in its own folder, save it
    with its outputs, and say what's wrong with it (D132)

    Errors the source's saved outputs have too (a cell that shows an
    error on purpose) don't count.
    """
    import subprocess
    import warnings

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellTimeoutError, DeadKernelError

    # zmq on Windows: "Proactor event loop does not implement add_reader"
    warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)

    from ..migrate import _dumps, _style
    from ..rubric._answers import _find_entries

    path = Path(notebook).resolve()
    raw = path.read_bytes().decode("utf-8")
    nb = nbformat.reads(raw, as_version=4)
    kernel = kernel_name or nb.metadata.get("kernelspec", {}).get("name") or "python3"
    nb.cells.insert(0, nbformat.v4.new_code_cell(_WATCH_CODE))
    client = NotebookClient(nb, kernel_name=kernel, timeout=timeout, allow_errors=True,
                            resources={"metadata": {"path": str(path.parent)}})
    result = RunResult()
    environment = {**os.environ, "KILOJOULE_NOTEBOOK": str(path)}  # the kernel's only: versions run side by side
    report_text, appended = None, False
    try:
        client.reset_execution_trackers()
        with client.setup_kernel(stderr=subprocess.DEVNULL, env=environment):  # the kernel's start-up notices
            for index, cell in enumerate(nb.cells):
                client.execute_cell(cell, index, execution_count=client.code_cells_executed + 1)
            run = json.loads(nbformat.writes(nb))
            found, missing = _find_entries(run)
            targets = list(found) + [m for m in missing if m not in found]
            last = nbformat.v4.new_code_cell(_REPORT_CODE.format(targets=targets, require=list(plan.require)))
            nb.cells.append(last)
            appended = True
            client.execute_cell(last, len(nb.cells) - 1, execution_count=client.code_cells_executed + 1)
            for out in last.get("outputs", []):
                text = out.get("text", "") if out.get("output_type") == "stream" else ""
                for line in text.splitlines():
                    if line.startswith(_TAG):
                        report_text = line[len(_TAG):]
                if out.get("output_type") == "error":
                    result.causes.setdefault("error", []).append(
                        f"checking: {out.get('ename')}: {out.get('evalue', '')}")
    except (CellTimeoutError, DeadKernelError) as error:
        result.causes.setdefault("error", []).append(f"{type(error).__name__}: {str(error).splitlines()[0]}")
    if appended:
        nb.cells.pop()
    nb.cells.pop(0)
    for cell in nb.cells:
        if cell.cell_type == "code" and cell.get("execution_count"):
            cell.execution_count -= 1
            for out in cell.get("outputs", []):
                if out.get("execution_count"):
                    out["execution_count"] -= 1
    data = json.loads(nbformat.writes(nb))
    baseline = _errors(plan.nb)
    for key, text in _errors(data).items():
        if key not in baseline:
            result.causes.setdefault("error", []).append(text)
    if report_text is not None:
        reported = json.loads(report_text)
        for cause in ("range", "solver", "finite", "sign", "require"):
            if reported.get(cause):
                result.causes.setdefault(cause, []).extend(reported[cause])
    elif "error" not in result.causes:
        result.causes["error"] = ["the check after the notebook didn't report"]
    result.answers = _find_entries(data)[0]
    result.nb = data
    text = raw.replace("\r\n", "\n")
    split, step, trailing = _style(text)
    out = _dumps(data, split, step=step) + trailing
    if "\r\n" in raw:
        out = out.replace("\n", "\r\n")
    path.write_bytes(out.encode("utf-8"))
    return result


# ----------------------------------------------------------- versions


def letters(count: int, start: int = 1) -> List[str]:
    """`count` version letters from the `start`-th (``A`` is 0): ``B`` …
    ``Z``, ``AA``, ``AB`` …"""
    out = []
    for n in range(start, start + count):
        text, k = "", n + 1
        while k:
            k, r = divmod(k - 1, 26)
            text = chr(65 + r) + text
        out.append(text)
    return out


def check_letter(letter: str) -> str:
    text = str(letter).strip().upper()
    if not re.fullmatch(r"[A-Z]+", text):
        raise VaryError(f"version {letter!r}: a version is named by letters, B, C ...")
    if text == "A":
        raise VaryError("version A is the notebook as written: build the problem folder itself")
    return text


@dataclass
class Attempt:
    """One draw of a version: its values and, if rejected, why"""

    number: int
    values: Dict[str, Value]
    causes: Dict[str, List[str]] = field(default_factory=dict)
    same_as_a: bool = False


@dataclass
class Version:
    """A version made (:func:`make_version`)

    :ivar letter: its letter
    :ivar folder: its folder, ``Versions/<letter>``
    :ivar notebook: its source there
    :ivar values: its values, or ``None`` if every draw was rejected
    :ivar attempts: each draw, the last one accepted
    :ivar answers: its find answers' records, when run
    :ivar warnings: things to check
    :ivar figures: the drawings it shows, path -> the hash of the problem's own
    :ivar unfinished: drawings whose PNG or PDF couldn't be made
    """

    letter: str
    folder: Path
    notebook: Path
    values: Optional[Dict[str, Value]] = None
    attempts: List[Attempt] = field(default_factory=list)
    answers: Dict[str, dict] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    figures: Dict[str, str] = field(default_factory=dict)
    unfinished: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.values is not None

    def describe(self) -> str:
        if self.values is None:
            return f"version {self.letter}: no draw passed in {len(self.attempts)} tries"
        shown = ", ".join(f"{n} = {v.shown}" for n, v in sorted(self.values.items()))
        rejected = sum(1 for a in self.attempts if a.causes)
        tail = f" ({rejected} draw{'s' * (rejected != 1)} rejected)" if rejected else ""
        return f"version {self.letter}: {shown}{tail}"


def _copy_files(plan: Plan, folder: Path):
    """The problem folder's other files (figures, data), which the copy
    reads as the source does"""
    from ..assignments._layout import GENERATED_FOLDERS
    from ._bank import PROBLEM_FILE

    skip = {plan.notebook.name, PROBLEM_FILE, VERSIONS_FOLDER, ".ipynb_checkpoints", *GENERATED_FOLDERS}
    for item in plan.folder.iterdir():
        if item.name in skip or item.name.startswith("."):
            continue
        target = folder / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".ipynb_checkpoints"))
        else:
            shutil.copy2(item, target)


def _write_notebook(plan: Plan, nb: dict, path: Path):
    from ..migrate import _dumps, _style

    text = plan.raw.replace("\r\n", "\n")
    split, step, trailing = _style(text)
    out = _dumps(nb, split, step=step) + trailing
    if "\r\n" in plan.raw:
        out = out.replace("\n", "\r\n")
    path.write_bytes(out.encode("utf-8"))


def _toml_value(value: Value) -> str:
    from ._bank import toml_string

    return value.text if isinstance(value.value, float) else toml_string(value.text)


def _write_record(plan: Plan, version: Version):
    from ._bank import toml_string

    digest = hashlib.sha256(plan.notebook.read_bytes()).hexdigest()
    lines = ["# Written by kiloJoule: a version of a problem (roadmap feature 22, D129-D132).",
             "# Made again by kilojoule assignments build FOLDER --version "
             f"{version.letter}; edits here are lost.",
             f"id = {toml_string(plan.id)}",
             f"version = {toml_string(version.letter)}",
             f"source = {toml_string(plan.notebook.name)}",
             f"source_sha256 = {toml_string(digest)}",
             f"salted = {'true' if plan.salt else 'false'}",
             f"draw = {len(version.attempts)}"]
    if version.unfinished:
        lines.append("figures_unfinished = [" + ", ".join(toml_string(n) for n in version.unfinished) + "]")
    lines += ["", "[values]"]
    for name, value in sorted((version.values or {}).items()):
        key = name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else toml_string(name)
        lines.append(f"{key} = {_toml_value(value)}")
    if version.figures:
        lines += ["", "[figures]  # the problem's drawings it shows, as they were"]
        lines += [f"{toml_string(name)} = {toml_string(digest)}" for name, digest in sorted(version.figures.items())]
    rejected = [a for a in version.attempts if a.causes]
    for attempt in rejected:
        lines += ["", "[[rejected]]", f"draw = {attempt.number + 1}",
                  "values = { " + ", ".join(
                      f"{n if re.fullmatch(r'[A-Za-z0-9_-]+', n) else toml_string(n)} = {_toml_value(v)}"
                      for n, v in sorted(attempt.values.items())) + " }"]
        for cause, found in attempt.causes.items():
            lines.append(f"{cause} = [" + ", ".join(toml_string(f) for f in found[:5]) + "]")
    (version.folder / VERSION_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_version(problem: Path, letter: str, check: bool = True, kernel_name: str | None = None, timeout: int = 600,
                 tries: int = TRIES, root: str | Path | None = None, plan: Optional[Plan] = None,
                 runner: Callable | None = None, pictures: bool = True) -> Version:
    """Make version `letter` of a problem: ``Versions/<letter>/``, its
    source with the drawn values written in, run and checked (D130-D132)

    :param problem: the problem folder, or its source notebook
    :param letter: ``B``, ``C`` ...
    :param check: run each draw and draw again when it fails (D132);
        without, the first draw is kept and the copy isn't run
    :param kernel_name: the kernel to run it in (default: the notebook's)
    :param timeout: seconds a cell may take
    :param tries: draws before giving up
    :param root: where ``Versions/`` goes (default: the problem folder)
    :param plan: the problem's :class:`Plan`, if read already
    :param runner: runs a draw's notebook, ``runner(path, plan)`` ->
        :class:`RunResult` (default: :func:`run_version`)
    :param pictures: write the version's values into the labels of the
        drawings it shows (:mod:`kilojoule.problems._figures`); without,
        only say which labels can't be
    :returns: a :class:`Version`, whose ``values`` is ``None`` if every
        draw was rejected
    """
    letter = check_letter(letter)
    plan = plan or read_plan(problem)
    base = Path(root) if root is not None else plan.folder
    folder = base / VERSIONS_FOLDER / letter
    folder.mkdir(parents=True, exist_ok=True)
    (folder / VERSION_FILE).unlink(missing_ok=True)  # an earlier draw's, which this one replaces
    _copy_files(plan, folder)
    notebook = folder / plan.notebook.name
    version = Version(letter, folder, notebook, warnings=list(plan.warnings))
    run = runner or (lambda path, p: run_version(path, p, kernel_name=kernel_name, timeout=timeout))
    a = plan.version_a()
    statement_warnings = []
    for number in range(tries):
        values = plan.draw(letter, number)
        attempt = Attempt(number, values)
        version.attempts.append(attempt)
        if all(values[n].same(a[n]) for n in values):
            attempt.same_as_a = True
            attempt.causes = {"same": ["the same values as version A"]}
            continue
        nb, statement_warnings = rewrite(plan, values)
        _write_notebook(plan, nb, notebook)
        if not check:
            version.values = values
            break
        result = run(notebook, plan)
        if result.ok:
            version.values = values
            version.answers = result.answers
            break
        attempt.causes = result.causes
    version.warnings += statement_warnings
    if version.values is not None:
        with _DRAWING:
            _draw_figures(plan, version, pictures)
        _write_record(plan, version)
    return version


#: one drawing at a time: matplotlib, which draws the labels, isn't thread-safe
_DRAWING = threading.Lock()


def make_versions(wanted: list[tuple[Path, str]], jobs: Optional[int] = None) -> List[Version]:
    """Make several versions (:func:`make_version`), some at once: most of
    a version's time is its kernel's

    :param wanted: ``(problem, letter)`` for each
    :param jobs: how many at once (default: one for every two of the
        computer's processors, up to 8)
    :returns: a :class:`Version` for each, in order
    """
    from concurrent.futures import ThreadPoolExecutor

    wanted = list(wanted)
    jobs = jobs or min(8, max(1, (os.cpu_count() or 2) // 2))
    if min(jobs, len(wanted)) < 2:
        return [make_version(problem, letter) for problem, letter in wanted]
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda item: make_version(*item), wanted))


def _draw_figures(plan: Plan, version: Version, pictures: bool):
    """Fill the labels of the drawings a version shows (D130), in its
    folder and the notebook's embedded pictures"""
    from ._figures import drawing_hashes, version_drawings, write_drawings

    nb = json.loads(version.notebook.read_bytes().decode("utf-8"))
    drawings = version_drawings(plan, nb, version.values)
    for drawing in drawings:
        version.warnings += drawing.warnings
    if not pictures:
        return
    version.figures = drawing_hashes(drawings, plan.folder)
    changed, version.unfinished, warnings = write_drawings(plan, nb, version.folder, drawings)
    version.warnings += warnings
    if changed:
        _write_notebook(plan, nb, version.notebook)


def build_version(problem: str | Path, letter: str, kernel_name: str | None = None, timeout: int = 600,
                  **build_options: Any) -> tuple[Version, ProblemBuild | None]:
    """Make version `letter` (:func:`make_version`) and build its folder
    (:func:`~kilojoule.assignments.build_problem`)

    :returns: ``(version, build)``; ``build`` is ``None`` if no draw passed
    """
    from ..assignments._problem import build_problem

    version = make_version(problem, letter, kernel_name=kernel_name, timeout=timeout)
    if not version.ok:
        return version, None
    build_options.pop("execute", None)
    built = build_problem(version.folder, **build_options)
    return version, built


# ------------------------------------------------------- problems check


@dataclass
class CheckReport:
    """What :func:`check_versions` found

    :ivar plan: the problem's varied givens
    :ivar versions: each version drawn
    :ivar unchanged: givens that change no answer when varied alone
    :ivar warnings: things to check
    """

    plan: Plan
    versions: List[Version] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    sensitivity: Dict[str, Optional[bool]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def rejections(self) -> Dict[str, List[Attempt]]:
        found = {}
        for version in self.versions:
            for attempt in version.attempts:
                for cause in attempt.causes:
                    if cause != "same":
                        found.setdefault(cause, []).append(attempt)
        return found

    def __str__(self):
        plan = self.plan
        lines = [f"{plan.id}: {plan.notebook.name}", "Varied:"]
        lines += [f"  {line}" for line in plan.describe()]
        made = [v for v in self.versions if v.ok]
        draws = sum(len([a for a in v.attempts if not a.same_as_a]) for v in self.versions)
        lines.append(f"Versions: {len(made)} of {len(self.versions)} drawn ({draws} draw"
                     f"{'s' * (draws != 1)} run)")
        for version in self.versions:
            lines.append(f"  {version.describe()}")
        seen = {}
        for version in made:
            key = tuple(sorted((n, v.text) for n, v in version.values.items()))
            if key in seen:
                lines.append(f"  version {version.letter} has the same values as version {seen[key]}")
            seen.setdefault(key, version.letter)
        rejections = self.rejections()
        if rejections:
            lines.append("Rejected draws:")
            for cause in CAUSES:
                attempts = rejections.get(cause)
                if not attempts:
                    continue
                lines.append(f"  {CAUSES[cause]}: {len(attempts)}")
                examples = list(dict.fromkeys(f for a in attempts for f in a.causes[cause]))
                lines += [f"    {e}" for e in examples[:3]]
                lines += [f"    given ranges: {g}" for g in self._leads(cause)]
        same = sum(1 for v in self.versions for a in v.attempts if a.same_as_a)
        if same:
            lines.append(f"Draws the same as version A, drawn again: {same}")
        if self.sensitivity:
            lines.append("Each given varied alone:")
            for name, changed in self.sensitivity.items():
                text = "changes an answer" if changed else (
                    "changes no answer" if changed is False else "couldn't be checked")
                lines.append(f"  {name}: {text}")
        notes = list(dict.fromkeys(self.warnings + plan.warnings))
        if notes:
            lines.append("Check:")
            lines += [f"  - {w}" for w in notes]
        return "\n".join(lines)

    def _leads(self, cause) -> List[str]:
        """The varied givens whose values in the draws rejected for `cause`
        are all beyond those of the versions drawn (or, for text, never
        in one), which points at the range to narrow"""
        rejected = [a for v in self.versions for a in v.attempts if cause in a.causes]
        passed = [v.values for v in self.versions if v.ok]
        out = []
        for name in sorted(self.plan.givens):
            bad = sorted({a.values[name].text for a in rejected}, key=_order)
            good = sorted({p[name].text for p in passed}, key=_order)
            if not bad:
                continue
            if not good:
                out.append(f"{name}: rejected at {', '.join(bad)}; no version passed")
                continue
            numbers = [_number(x) for x in bad + good]
            if all(n is not None for n in numbers):
                low, high = _number(good[0]), _number(good[-1])
                if _number(bad[0]) > high:
                    out.append(f"{name}: rejected at {', '.join(bad)}, above {good[-1]}, the largest that passed")
                elif _number(bad[-1]) < low:
                    out.append(f"{name}: rejected at {', '.join(bad)}, below {good[0]}, the smallest that passed")
            elif set(bad) - set(good):
                out.append(f"{name}: rejected at {', '.join(x for x in bad if x not in good)}, which never passed")
        return out


def _order(text: str):
    number = _number(text)
    return (0, number, "") if number is not None else (1, 0.0, text)


def _answers_differ(a: Dict[str, dict], b: Dict[str, dict]) -> bool:
    for target in set(a) | set(b):
        x, y = a.get(target), b.get(target)
        if x is None or y is None:
            return True
        bx, by = x.get("base"), y.get("base")
        xs = bx if isinstance(bx, list) else [bx]
        ys = by if isinstance(by, list) else [by]
        if len(xs) != len(ys) or any(not math.isclose(p, q, rel_tol=1e-9, abs_tol=1e-12) for p, q in zip(xs, ys)):
            return True
    return False


def check_versions(problem: str | Path, count: int = 10, sensitivity: bool = True, kernel_name: str | None = None,
                   timeout: int = 600, tries: int = TRIES, runner: Callable | None = None) -> CheckReport:
    """Draw versions ``B`` … of a problem in a scratch folder, as
    ``build --version`` would, and report the draws rejected and why
    (D132); with `sensitivity`, also vary each given alone from version
    A and say which change no answer

    :param problem: a problem's ID, folder or source notebook
    """
    from ..rubric._answers import _find_entries

    folder = _problem_folder(problem)
    plan = read_plan(folder)
    report = CheckReport(plan)
    with tempfile.TemporaryDirectory(prefix="kj-versions-") as scratch:
        for letter in letters(count):
            report.versions.append(make_version(folder, letter, kernel_name=kernel_name, timeout=timeout,
                                                tries=tries, root=scratch, plan=plan, runner=runner,
                                                pictures=False))
        if sensitivity:
            baseline = _find_entries(plan.nb)[0]
            if not baseline:
                report.warnings.append("the source has no saved find answers to compare with: run and save it "
                                       "to check which givens change an answer")
            else:
                a = plan.version_a()
                run = runner or (lambda path, p: run_version(path, p, kernel_name=kernel_name, timeout=timeout))
                alone = Path(scratch) / "alone"
                alone.mkdir()
                _copy_files(plan, alone)
                for name in sorted(n for n, g in plan.givens.items() if g.spec is not None) + \
                        [", ".join(s.names) for s in plan.sets]:
                    other = _other_value(plan, name, a)
                    if other is None:
                        report.sensitivity[name] = None
                        continue
                    nb, _ = rewrite(plan, {**a, **other})
                    path = alone / plan.notebook.name
                    _write_notebook(plan, nb, path)
                    result = run(path, plan)
                    if not result.answers:
                        report.sensitivity[name] = None
                        continue
                    report.sensitivity[name] = _answers_differ(baseline, result.answers)
                report.unchanged = [n for n, changed in report.sensitivity.items() if changed is False]
                for name in report.unchanged:
                    report.warnings.append(f"varying {name} alone changes no answer")
    return report


def _other_value(plan: Plan, name: str, a: Dict[str, Value]) -> Optional[Dict[str, Value]]:
    """A value of `name` (or a set's row, for ``"x, y"``) other than
    version A's: the nearest to it"""
    if name in plan.givens:
        spec = plan.givens[name].spec
        choices = spec.choices()
        if choices is None:
            low, high = float(spec.low), float(spec.high)
            mid = _two_figures((low + high) / 2)
            other = mid if not spec.value(mid).same(a[name]) else _two_figures(low + (high - low) / 4)
            return {name: spec.value(other)}
        options = [c for c in choices if not spec.value(c).same(a[name])]
        if not options:
            return None
        if spec.numeric:
            options.sort(key=lambda c: abs(float(c) - a[name].value))
        return {name: spec.value(options[0])}
    for group in plan.sets:
        if ", ".join(group.names) == name:
            for row in group.rows:
                values = {n: group.value(n, t) for n, t in zip(group.names, row)}
                if not all(values[n].same(a[n]) for n in values):
                    return values
    return None


def _problem_folder(problem) -> Path:
    """A problem's folder, from its ID, folder or notebook"""
    from ._bank import ID_RE

    text = str(problem)
    if ID_RE.fullmatch(text) and not Path(text).exists():
        from . import get

        return get(text).folder
    return Path(problem)
