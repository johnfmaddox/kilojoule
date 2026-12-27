r"""Rewrite notebooks written for an older kilojoule

kilojoule's syntax may change until version 1.0. Each change that would
break an existing notebook comes with a rule here that rewrites the old
form into the new one::

    python -m kilojoule.migrate NOTEBOOK.ipynb ...           # show the changes
    python -m kilojoule.migrate --write NOTEBOOK.ipynb ...   # make them

Without ``--write`` nothing is changed: the changes are shown as a diff of
each cell. With it, only the sources of the changed cells are rewritten;
the rest of each file stays as it was.
Outputs are left as they are, so re-run a notebook after migrating it.

The rules:

- ``repeat-flags``: ``%%showcalc --repeat-for "i in comps"`` (or ``-r``)
  ran the cell's code once for each value. The cell becomes a ``for``
  loop, which is shown as each equation once, then a line
  per pass. ``--repeat-n N`` (``-n``) becomes ``for _ in range(N):``.
- ``kilojoule-magic`` (D223): ``%%showcalc``, the cell magic's name until
  kiloJoule 0.7.0, becomes ``%%kilojoule``, and the line magic
  ``%showcalc`` becomes ``%kilojoule``.
- ``template-imports``: ``from kilojoule.templates.kSI_C import *`` (and
  the other template imports) becomes ``from kilojoule import *`` and
  ``setup("thermo", units="kSI", T="degC")``, plus the lines for names
  the template gave and the notebook uses (``import kilojoule``,
  ``water``, ``export_html``, ``scipy``, ``bisect``).
- ``gamma-column``: in a notebook that used a thermo template, the
  table column for the ratio of specific heats, ``k[...]``, is
  ``gamma[...]``.
- ``humidair-object``: in a notebook that used a humid-air template,
  the ``humidair`` object is created in the notebook,
  ``air = humidair.Properties()``, and used as ``air``.
- ``kj-namespace`` (D56): ``from kilojoule import *`` becomes
  ``import kilojoule as kj`` and ``from kilojoule.symbols import *``,
  and kiloJoule's functions and objects are reached through ``kj``:
  ``kj.setup(...)``, ``kj.states.fix(...)``, ``kj.Summary()``,
  ``kj.realfluid.Properties(...)``. A name the notebook binds itself
  is left alone. ``import numpy as np`` and ``import
  matplotlib.pyplot as plt`` are added where the notebook uses them.
  ``#=`` lines keep ``formulas.NAME`` (D49).
- ``nbgrader`` (roadmap D82, D83): nbgrader cell metadata (CoCalc's)
  marks what the student version removes; kiloJoule marks what it keeps
  (:mod:`kilojoule.assignments`). Each cell CoCalc kept gets ``#[student]``
  on its first line (``<!--[student]-->`` in Markdown, ``locked`` added for
  a locked or graded cell) unless it's part of the problem statement,
  which is kept without a mark. A cell with hidden tests gets a
  ``#[student locked]`` on each statement outside them. The metadata is
  then dropped, so the file is rewritten in its own JSON style. A cell
  that can't be converted keeps its metadata and is listed.
"""

import argparse
import ast
import difflib
import io
import json
import re
import shlex
import sys
import tokenize
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import _magic

#: the cell magic's flags removed in favor of a for loop in the cell
REPEAT_FLAGS = {"--repeat-for": "for", "-r": "for", "--repeat-n": "n", "-n": "n"}


@dataclass
class Rule:
    """A rewrite of one old form

    :ivar name: what the rule is called in messages
    :ivar apply: a code cell's source and the notebook's
        :class:`Context` -> the cell's new source, or ``None`` if the
        rule doesn't apply. Raises :class:`ValueError` for a cell it
        applies to but can't rewrite, saying why.
    """

    name: str
    apply: Callable[[str, "Context"], Optional[str]]


@dataclass
class Context:
    """What the rules need to know about the whole notebook, read before
    any cell changes

    :ivar template: the template module it imported (``"templates.kSI_C"``,
        ``"fluids"``), or ``None``
    :ivar names: every name its code uses
    :ivar assigned: the names its code assigns at the start of a line
    :ivar attributes: whether its code uses ``kilojoule.<name>`` outside
        an import
    :ivar imports: the names its own import statements bind
    :ivar air: the name the humid-air object gets
    :ivar set_up: whether ``template-imports`` has written the
        ``setup()`` line, in an earlier cell
    :ivar star: whether it imports ``from kilojoule import *`` (or a
        template, which ``template-imports`` rewrites into it)
    :ivar kj_done: whether ``kj-namespace`` has written the import
        lines, in an earlier cell
    """

    template: Optional[str] = None
    names: set = field(default_factory=set)
    assigned: set = field(default_factory=set)
    attributes: bool = False
    imports: set = field(default_factory=set)
    air: str = "air"
    set_up: bool = False  # setup() written: a later import of the template goes
    star: bool = False
    kj_done: bool = False


@dataclass
class Change:
    """A cell a rule rewrote, or couldn't (`problem`)"""

    cell: int
    rule: str
    before: str
    after: Optional[str] = None
    problem: Optional[str] = None
    note: Optional[str] = None  # a change besides the source's (metadata)


# ------------------------------------------------------------ repeat flags


def repeat_flags(magic_line: str) -> list:
    """The cell magic's repeat flags in `magic_line`, as ``[(flag,
    value, kind)]`` with `kind` ``"for"`` or ``"n"``, and the other
    arguments: ``(repeats, others)``

    :raises ValueError: if the line can't be split into arguments, or a
        flag has no value
    """
    words = shlex.split(magic_line)
    repeats, others = [], []
    k = 0
    while k < len(words):
        word = words[k]
        name, equals, value = word.partition("=")
        if name in REPEAT_FLAGS and name.startswith("--") and equals:
            repeats.append((name, value, REPEAT_FLAGS[name]))
        elif word in REPEAT_FLAGS:
            if k + 1 >= len(words):
                raise ValueError(f"`{word}` has no value")
            repeats.append((word, words[k + 1], REPEAT_FLAGS[word]))
            k += 1
        elif word[:2] in ("-r", "-n") and len(word) > 2 and not word.startswith("--"):
            # -r"i in x": the short flag with its value attached
            repeats.append((word[:2], word[2:], REPEAT_FLAGS[word[:2]]))
        else:
            others.append(word)
        k += 1
    return repeats, others


def _string_rows(code: str) -> set:
    """The rows (from 1) of `code` that start inside a string written over
    several lines, whose indentation is part of the string"""
    rows, starts = set(), []
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    starting = {tokenize.FSTRING_START, getattr(tokenize, "TSTRING_START", None)} - {None}
    ending = {tokenize.FSTRING_END, getattr(tokenize, "TSTRING_END", None)} - {None}
    for token in tokens:
        if token.type in starting:
            starts.append(token.start[0])
            continue
        if token.type in ending:
            first = starts.pop()
        elif token.type == tokenize.STRING:
            first = token.start[0]
        else:
            continue
        rows.update(range(first + 1, token.end[0] + 1))
    return rows


def indent_block(code: str, indent: str = "    ") -> str:
    """`code` indented one level, apart from blank lines and the lines
    inside a string written over several lines"""
    inside = _string_rows(code)
    lines = code.split("\n")
    return "\n".join(
        line if (not line.strip() or row in inside) else indent + line for row, line in enumerate(lines, start=1)
    )


def repeat_to_for(source: str) -> Optional[str]:
    """Rule ``repeat-flags``: a ``%%showcalc --repeat-for "i in x"`` cell
    as a ``for`` loop over its code, under the name the cell gives the magic

    :raises ValueError: if the cell can't be rewritten (two repeat flags,
        a ``--repeat-for`` value that isn't ``target in iterable``, or
        code that doesn't parse)
    """
    magic_line, newline, body = source.partition("\n")
    if not _magic.is_magic_line(magic_line):
        return None
    repeats, others = repeat_flags(magic_line)
    if not repeats:
        return None
    if len(repeats) > 1:
        raise ValueError("the cell has more than one repeat flag; rewrite it by hand")
    flag, value, kind = repeats[0]
    if kind == "for":
        target, found, iterable = value.partition(" in ")
        target, iterable = target.strip(), iterable.strip()
        if not found or not target or not iterable:
            raise ValueError(f"`{flag} {value!r}` isn't of the form 'name in values'")
        header = f"for {target} in {iterable}:"
    else:
        header = f"for _ in range({value.strip()}):"
    try:
        ast.parse(header + "\n    pass\n")
    except SyntaxError:
        raise ValueError(f"`{flag} {value!r}` doesn't make a valid for loop ({header})") from None
    trailing = body[len(body.rstrip()) :]
    code = body.rstrip()
    try:
        ast.parse(code)
    except SyntaxError as e:
        raise ValueError(f"the cell's code doesn't parse ({e.msg}, line {e.lineno})") from None
    if not code.strip():
        code = "pass"
    line = shlex.join([others[0], *others[1:]])
    return f"{line}\n{header}\n{indent_block(code)}{trailing}"


# --------------------------------------------------------- template imports

#: each template import: (preset, units, T) for setup(); None leaves the
#: preset's default
TEMPLATES = {
    "templates.default": ("thermo", "kSI", None),
    "templates.kSI": ("thermo", "kSI", None),
    "templates.thermo": ("thermo", "kSI", None),
    "thermo": ("thermo", "kSI", None),
    "templates.colab": ("thermo", "kSI", None),
    "templates.kSI_C": ("thermo", "kSI", "degC"),
    "templates.kSI_K": ("thermo", "kSI", "K"),
    "templates.SI": ("thermo", "SI", None),
    "templates.SI_C": ("thermo", "SI", "degC"),
    "templates.USCS_F": ("thermo", "USCS", "degF"),
    "templates.USCS_R": ("thermo", "USCS", "degR"),
    "templates.humidair_default": ("humid air", "kSI", "degC"),
    "templates.humidair_USCS_F": ("humid air", "USCS", "degF"),
    "templates.ht": ("heat transfer", None, None),
    "heat": ("heat transfer", None, None),
    "fluids": ("fluids", None, None),
    "templates.fluids": ("fluids", None, None),
}

_TEMPLATE_IMPORT = re.compile(
    r"^(?P<indent>[ \t]*)from[ \t]+kilojoule\.(?P<module>[\w.]+)[ \t]+import[ \t]+\*"
    r"[ \t]*(?P<comment>#.*)?$")
_IMPORT_LINE = re.compile(r"^\s*(from\s+\S+\s+)?import\s")
# a name bound at the start of a line (`k = 1.4`, not `k['mix'] = 1.4`)
_ASSIGNED = re.compile(r"^[ \t]*([A-Za-z_]\w*)[ \t]*=(?!=)", re.M)


def setup_call(template: str) -> str:
    """The ``setup(...)`` line that replaces a template import"""
    preset, units, T = TEMPLATES[template]
    arguments = [repr(preset).replace("'", '"')]
    if units:
        arguments.append(f'units="{units}"')
    if T:
        arguments.append(f'T="{T}"')
    return f"setup({', '.join(arguments)})"


def _code_lines(source: str):
    """The lines of a cell that are Python, without magics and shell lines"""
    for line in source.splitlines():
        if line.lstrip().startswith(("%", "!")):
            continue
        yield line


def _names(code: str) -> set:
    """The names `code` uses, from its tokens (not inside strings or
    comments); falls back to a regex if it doesn't tokenize"""
    try:
        return {t.string for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type == tokenize.NAME}
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", code))


def _bound_by_import(line: str) -> set:
    """The names an import line binds: ``from a import b as c, d`` binds
    c and d, ``import numpy as np`` np, ``import a.b`` a"""
    code = line.split("#")[0].strip()
    if code.startswith("from "):
        imported = code.split(" import ", 1)[-1] if " import " in code else ""
        return set(re.findall(r"[A-Za-z_]\w*", imported))
    names = set()
    for part in code.removeprefix("import").split(","):
        words = part.split()
        if len(words) == 3 and words[1] == "as":
            names.add(words[2])
        elif words:
            names.add(words[0].split(".")[0])
    return names


def notebook_context(sources: list) -> Context:
    """The :class:`Context` of a notebook's code cells

    :raises ValueError: if it imports two templates that set up differently
    """
    context = Context()
    templates = []
    for source in sources:
        code = "\n".join(_code_lines(source))
        context.names |= _names(code)
        context.assigned |= set(_ASSIGNED.findall(code))
        for line in code.splitlines():
            match = _TEMPLATE_IMPORT.match(line)
            if match and match["module"] in TEMPLATES:
                templates.append(match["module"])
            elif _STAR_IMPORT.match(line):
                context.star = True
            elif _IMPORT_LINE.match(line):
                context.imports |= _bound_by_import(line)
            elif re.search(r"(?<![\w.])kilojoule\.\w", line):
                context.attributes = True
    calls = {setup_call(t) for t in templates}
    if len(calls) > 1:
        raise ValueError(f"it imports {len(set(templates))} templates "
                         f"({', '.join(sorted(set(templates)))}); choose one setup() by hand")
    context.template = templates[0] if templates else None
    context.star = context.star or bool(templates)
    if "air" in context.names:
        context.air = "humid_air"
    return context


def template_imports(source: str, context: Context) -> Optional[str]:
    """Rule ``template-imports``: a template's star import as
    ``from kilojoule import *`` and ``setup(...)``, plus the lines for
    the names the template gave that the notebook uses"""
    lines = source.split("\n")
    for index, line in enumerate(lines):
        match = _TEMPLATE_IMPORT.match(line)
        if match and match["module"] in TEMPLATES:
            break
    else:
        return None
    if context.set_up:
        # setup() is in an earlier cell; running it again would empty the
        # table, where importing the template again changed nothing
        kept = [line for line in lines if not (_TEMPLATE_IMPORT.match(line)
                                               and _TEMPLATE_IMPORT.match(line)["module"] in TEMPLATES)]
        return "\n".join(kept)
    context.set_up = True
    template, indent = match["module"], match["indent"]
    comment = f"  {match['comment']}" if match["comment"] else ""
    new = [f"from kilojoule import *{comment}", setup_call(template)]
    if context.attributes and "kilojoule" not in context.imports:
        new.append("import kilojoule")
    preset = TEMPLATES[template][0]
    if preset == "humid air":
        new.append(f"{context.air} = humidair.Properties()")
        if "water" in context.names and "water" not in context.assigned:
            new.append('water = realfluid.Properties("Water")')
    if template == "fluids" and "export_html" in context.names and "export_html" not in context.imports:
        new.append("from kilojoule.solution_hash import export_html")
    if template == "templates.ht":
        if "scipy" in context.names and "scipy" not in context.imports | context.assigned:
            new.append("import scipy")
        if "bisect" in context.names and "bisect" not in context.imports | context.assigned:
            new.append("from scipy.optimize import bisect")
    lines[index:index + 1] = [indent + text for text in new]
    # a second import of the same template, in the same cell, goes
    lines = [line for k, line in enumerate(lines)
             if k < index + len(new) or not (_TEMPLATE_IMPORT.match(line)
                                             and _TEMPLATE_IMPORT.match(line)["module"] in TEMPLATES)]
    return "\n".join(lines)


def _replace_names(source: str, wanted) -> Optional[str]:
    """`source` with each NAME or STRING token for which ``wanted(tokens,
    k)`` gives a replacement replaced, keeping everything else as written

    :raises ValueError: if the cell's code doesn't tokenize
    """
    magic = []
    body = source
    if body.startswith("%%"):  # a cell magic's line isn't Python
        first, newline, body = body.partition("\n")
        magic.append(first + newline)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(body).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError) as e:
        raise ValueError(f"the cell's code doesn't tokenize ({e})") from None
    edits = []
    for k, token in enumerate(tokens):
        if token.type not in (tokenize.NAME, tokenize.STRING):
            continue
        replacement = wanted(tokens, k)
        if replacement is not None:
            edits.append((token.start, token.end, replacement))
    if not edits:
        return None
    # (row, column) -> offset in `body`; a string may span lines
    starts = [0]
    for line in body.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    for (row, col), (end_row, end_col), text in reversed(edits):
        start, end = starts[row - 1] + col, starts[end_row - 1] + end_col
        body = body[:start] + text + body[end:]
    return "".join(magic) + body


# `k[` as a name in text: not `.k[`, `mk[` or `k_1[`
_K_IN_TEXT = re.compile(r"(?<![\w.])k(?=\s*\[)")


def _neighbor(tokens, k, step):
    """the next (or previous) token that isn't a line break or comment"""
    k += step
    while 0 <= k < len(tokens) and tokens[k].type in (
            tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
        k += step
    return tokens[k] if 0 <= k < len(tokens) else None


def gamma_column(source: str, context: Context) -> Optional[str]:
    """Rule ``gamma-column``: in a notebook that used a thermo template,
    ``k[...]``, the column for the ratio of specific heats, as
    ``gamma[...]``

    :raises ValueError: if the notebook also assigns ``k`` itself, so
        ``k[...]`` may not be the column
    """
    if context.template is None or TEMPLATES[context.template][0] != "thermo":
        return None
    if not re.search(r"(?<![\w.])k\s*\[", source):
        return None

    def wanted(tokens, k):
        token = tokens[k]
        if token.type == tokenize.STRING:
            # names in a string, as solution checks write them
            # ("T[2] k['mix']"); the stored hashes are regenerated anyway
            if "k" in context.assigned:
                return None
            renamed = _K_IN_TEXT.sub("gamma", token.string)
            return renamed if renamed != token.string else None
        before, after = _neighbor(tokens, k, -1), _neighbor(tokens, k, 1)
        if token.string != "k" or after is None or after.string != "[":
            return None
        if before is not None and before.string == ".":
            return None
        if "k" in context.assigned:
            raise ValueError("the notebook assigns k as well as using the table column k[...] "
                             "(now gamma[...]); rename by hand")
        return "gamma"

    return _replace_names(source, wanted)


def humidair_object(source: str, context: Context) -> Optional[str]:
    """Rule ``humidair-object``: in a notebook that used a humid-air
    template, the ``humidair`` object (which the template created) as
    ``air``, created in the import cell by ``template-imports``"""
    if context.template is None or TEMPLATES[context.template][0] != "humid air":
        return None
    if "humidair" not in source:
        return None

    def wanted(tokens, k):
        token = tokens[k]
        if token.string != "humidair":
            return None
        before, after = _neighbor(tokens, k, -1), _neighbor(tokens, k, 1)
        if before is not None and before.string in (".", "import"):
            return None  # kilojoule.humidair, import humidair
        if after is not None and after.string == ".":
            attribute = _neighbor(tokens, k + 1, 1)
            if attribute is not None and attribute.string == "Properties":
                return None  # humidair.Properties(...): the module
        return context.air

    return _replace_names(source, wanted)


# ------------------------------------------------------------ kj namespace

#: what ``from kilojoule import *`` gave before D56 that is now reached
#: as ``kj.<name>``; the math, Quantity, Unknown and the columns come with
#: ``from kilojoule.symbols import *``
KJ_NAMES = frozenset({
    "setup", "params", "Style", "realfluid", "idealgas", "humidair", "solid", "constants",
    "ureg", "Summary", "Equation", "formulas", "Formula", "Text", "Design", "maximize",
    "minimize", "target", "tradeoff", "Calculations", "set_latex", "QuantityTable",
    "ProcessTable", "check_solutions", "store_solutions", "name_and_date",
    "states", "processes",
})

#: names ``from kilojoule import *`` gave before D56 that are gone, as
#: they are other packages': the notebook imports them itself
_OWN_IMPORTS = {
    "np": "import numpy as np",
    "plt": "import matplotlib.pyplot as plt",
    "Image": "from IPython.display import Image",
}

#: names that are gone with no replacement the rule can write
_GONE = {
    "moody_friction_factor": "moody_friction_factor is now kj.formulas.moody_friction_factor, "
                             "with the formula's symbols (Re_D, epsilon, D); rewrite the call by hand",
    "properties_dict": "properties_dict is gone; use a column's units, kj.states.dict[name].units",
}

_KJ_NAME_IN_TEXT = re.compile(r"(?<![\w.])(" + "|".join(sorted(KJ_NAMES | set(_GONE))) + r")\b")
_STAR_IMPORT = re.compile(r"^(?P<indent>[ \t]*)from[ \t]+kilojoule[ \t]+import[ \t]+\*[ \t]*(?P<comment>#.*)?$")


def kj_namespace(source: str, context: Context) -> Optional[str]:
    """Rule ``kj-namespace`` (D56): ``from kilojoule import *`` as the two
    import lines, and kiloJoule's functions and objects as ``kj.<name>``

    :raises ValueError: if the notebook uses a name that's gone with no
        replacement the rule can write, or binds ``kj`` itself
    """
    if not context.star:
        return None
    if "kj" in context.assigned or "kj" in context.imports:
        raise ValueError("the notebook binds `kj` itself; rename it before migrating to `import kilojoule as kj`")
    lines = source.split("\n")
    for index, line in enumerate(lines):
        match = _STAR_IMPORT.match(line)
        if match:
            break
    else:
        index = None
    if index is not None:
        if context.kj_done:
            del lines[index]  # imported again in a later cell: once is enough
        else:
            context.kj_done = True
            comment = f"  {match['comment']}" if match["comment"] else ""
            indent = match["indent"]
            new = [f"import kilojoule as kj{comment}", "from kilojoule.symbols import *"]
            for name, line_ in _OWN_IMPORTS.items():
                if name in context.names and name not in context.imports | context.assigned:
                    new.append(line_)
            lines[index:index + 1] = [indent + text for text in new]
    source = "\n".join(lines)

    own = context.assigned | context.imports

    def wanted(tokens, k):
        token = tokens[k]
        if token.type != tokenize.NAME or token.string in own:
            return None
        name = token.string
        if name not in KJ_NAMES and name not in _GONE:
            return None
        before, after = _neighbor(tokens, k, -1), _neighbor(tokens, k, 1)
        if before is not None and before.string in (".", "def", "class", "import", "as"):
            return None  # an attribute, a definition or an import of its own
        if after is not None and after.string == "=" and before is not None and before.string in ("(", ","):
            return None  # a keyword argument, f(states=...)
        if name in _GONE:
            raise ValueError(_GONE[name])
        return f"kj.{name}"

    if not _KJ_NAME_IN_TEXT.search(source):
        return source  # nothing to rewrite, so no need for the cell to tokenize
    rewritten = _replace_names(source, wanted)
    return source if rewritten is None else rewritten


def kilojoule_magic(source: str) -> Optional[str]:
    """Rule ``kilojoule-magic`` (D223): ``%%showcalc``, the cell magic's
    name until kiloJoule 0.7.0, as ``%%kilojoule``, and the line magic
    ``%showcalc`` as ``%kilojoule``. The flags and the cell's code stay as
    they are."""
    return _magic.renamed(source)


RULES = [
    Rule("repeat-flags", lambda source, context: repeat_to_for(source)),
    Rule("kilojoule-magic", lambda source, context: kilojoule_magic(source)),
    Rule("template-imports", template_imports),
    Rule("gamma-column", gamma_column),
    Rule("humidair-object", humidair_object),
    Rule("kj-namespace", kj_namespace),
]


# ----------------------------------------------------------------- nbgrader

_STUBS = ("YOUR ANSWER HERE", "# YOUR CODE HERE\nraise NotImplementedError()")
_HIDDEN = re.compile(r"^[ \t]*#+[ \t]*(BEGIN|END) HIDDEN TESTS[ \t]*$", re.M)


def _with_first_line(source: str, line: str) -> str:
    """`source` with `line` added as its first line, after a ``%%`` magic"""
    lines = source.split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), 0)
    at = first + 1 if lines[first].lstrip().startswith("%%") else first
    return "\n".join(lines[:at] + [line] + lines[at:])


def _mark_outside_hidden(source: str, marker: str) -> str:
    """`source` with `marker` on each top-level statement outside its
    hidden-test regions: ending the statement's last line, or on its own
    line above it if that line has a comment

    :raises ValueError: if it can't be done
    """
    lines = source.split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), 0)
    offset = first + 1 if lines[first].lstrip().startswith("%%") else 0
    body = "\n".join(lines[offset:])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # "\d" in a string
            tree = ast.parse(body)
    except SyntaxError:
        raise ValueError("the cell with hidden tests isn't valid Python: convert it by hand") from None
    regions, start = [], None
    for m in _HIDDEN.finditer(body):
        row = body.count("\n", 0, m.start()) + 1
        if m.group(1) == "BEGIN":
            start = row
        elif start is not None:
            regions.append((start, row))
            start = None
    if start is not None:
        raise ValueError("a BEGIN HIDDEN TESTS has no END: convert the cell by hand")
    comment_rows = {tok.start[0] for tok in tokenize.generate_tokens(io.StringIO(body).readline)
                    if tok.type == tokenize.COMMENT}
    body_lines = body.split("\n")
    body_first = next((i for i, ln in enumerate(body_lines) if ln.strip()), 0) + 1
    above = []
    for statement in tree.body:
        if any(a <= statement.lineno <= b for a, b in regions):
            continue
        last = statement.end_lineno
        if last not in comment_rows:
            body_lines[last - 1] = body_lines[last - 1].rstrip() + f"  {marker}"
        elif statement.lineno > body_first:
            above.append(statement.lineno)
        else:
            raise ValueError("the cell's first statement ends in a comment: convert the cell by hand")
    for row in sorted(above, reverse=True):
        body_lines.insert(row - 1, marker)
    return "\n".join(lines[:offset] + body_lines)


def nbgrader_markers(nb: dict) -> list:
    """Turn nbgrader cell metadata into ``#[student]`` markers, in place
    (the ``nbgrader`` rule)

    :returns: a :class:`Change` for each cell changed or that couldn't be
    """
    cells = nb.get("cells", [])
    if not any("nbgrader" in c.get("metadata", {}) for c in cells):
        return []
    from .assignments._student import statement_cells

    statement = statement_cells(cells)
    changes = []
    for index, cell in enumerate(cells):
        metadata = cell.get("metadata", {})
        g = metadata.get("nbgrader") or {}
        kind = cell.get("cell_type")
        before = _source(cell)
        after, note = before, None
        try:
            if g.get("remove"):
                if index in statement:
                    raise ValueError(
                        f"marked remove, but it's part of the problem statement ({statement[index]}), "
                        "which the student version keeps: move it out of that section, or delete it")
                note = "removed from the student version, as before"
            elif not before.strip():
                note = "empty"
            elif index in statement:
                note = f"kept as part of the problem statement ({statement[index]})"
            else:
                locked = bool(g.get("locked") or g.get("grade"))
                if g.get("solution") and before.strip() not in _STUBS:
                    raise ValueError("an nbgrader solution cell, which students fill in: convert it by hand")
                words = "student locked" if locked else "student"
                if kind == "markdown":
                    after = _with_first_line(before, f"<!--[{words}]-->")
                elif kind == "code" and _HIDDEN.search(before):
                    after = _mark_outside_hidden(before, f"#[{words}]")
                elif kind == "code":
                    after = _with_first_line(before, f"#[{words}]")
                else:
                    raise ValueError(f"a {kind} cell kept in the student version: mark it by hand")
        except ValueError as e:
            changes.append(Change(index, "nbgrader", before, problem=str(e)))
            continue
        if "nbgrader" not in metadata and after == before:
            continue
        metadata.pop("nbgrader", None)
        if after != before:
            if isinstance(cell.get("source"), list):
                cell["source"] = after.splitlines(keepends=True)
            else:
                cell["source"] = after
        changes.append(Change(index, "nbgrader", before, after, note=None if after != before else note))
    return changes


# ---------------------------------------------------------------- notebooks


def _source(cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def migrate_notebook(nb: dict) -> list:
    """Apply every rule to the code cells of `nb` (a notebook's JSON, as a
    dict), in place

    :returns: a :class:`Change` for each cell a rule rewrote or couldn't
    """
    changes = []
    code_cells = [(i, c) for i, c in enumerate(nb.get("cells", [])) if c.get("cell_type") == "code"]
    try:
        context = notebook_context([_source(c) for _, c in code_cells])
    except ValueError as e:
        return [Change(code_cells[0][0] if code_cells else 0, "template-imports", "",
                       problem=str(e))] + nbgrader_markers(nb)
    for index, cell in code_cells:
        for rule in RULES:
            before = _source(cell)
            try:
                after = rule.apply(before, context)
            except ValueError as e:
                changes.append(Change(index, rule.name, before, problem=str(e)))
                continue
            if after is None or after == before:
                continue
            changes.append(Change(index, rule.name, before, after))
            if isinstance(cell.get("source"), list):
                cell["source"] = after.splitlines(keepends=True)
            else:
                cell["source"] = after
    changes += nbgrader_markers(nb)
    return changes


def _dumps(obj, split=False, level=0, step=1) -> str:
    """JSON as Jupyter writes it, indented by `step`; with `split`, an
    empty ``{}`` or ``[]`` is written over two lines, as older notebooks
    have them"""
    pad, end = " " * (step * (level + 1)), " " * (step * level)
    if isinstance(obj, dict | list):
        opening, closing = "{}" if isinstance(obj, dict) else "[]"
        if not obj:
            return f"{opening}\n{end}{closing}" if split else opening + closing
        if isinstance(obj, dict):
            items = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {_dumps(v, split, level + 1, step)}" for k, v in obj.items()]
        else:
            items = [pad + _dumps(v, split, level + 1, step) for v in obj]
        return opening + "\n" + ",\n".join(items) + "\n" + end + closing
    return json.dumps(obj, ensure_ascii=False)


def _style(raw: str) -> tuple:
    """``(split, step, trailing)``: how a notebook's JSON was written, so
    it can be written back the same way (Jupyter's own style if it
    isn't one of these)"""
    nb = json.loads(raw)
    for step in (1, 2, 4):
        for split in (False, True):
            text = _dumps(nb, split, step=step)
            for trailing in ("\n", ""):
                if text + trailing == raw:
                    return split, step, trailing
    return False, 1, "\n"


_WHITESPACE = re.compile(r"[ \t\n\r]*")
_SCALAR = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null")


@dataclass
class _Span:
    """Where a JSON value is in the text: ``text[start:end]``, and its
    members' spans (a dict for an object, a list for an array)"""

    start: int
    end: int
    members: object = None


def _locate(text: str, pos: int = 0) -> _Span:
    """The span of the JSON value at `pos` in `text`, and its members'"""
    pos = _WHITESPACE.match(text, pos).end()
    if text[pos] == '"':
        return _Span(pos, json.decoder.scanstring(text, pos + 1)[1])
    if text[pos] not in "{[":
        return _Span(pos, _SCALAR.match(text, pos).end())
    is_object, close = text[pos] == "{", "}" if text[pos] == "{" else "]"
    members = {} if is_object else []
    i = _WHITESPACE.match(text, pos + 1).end()
    while text[i] != close:
        if is_object:
            key, i = json.decoder.scanstring(text, i + 1)
            i = _WHITESPACE.match(text, i).end() + 1  # past the colon
            members[key] = span = _locate(text, i)
        else:
            span = _locate(text, i)
            members.append(span)
        i = _WHITESPACE.match(text, span.end).end()
        if text[i] == ",":
            i = _WHITESPACE.match(text, i + 1).end()
    return _Span(pos, i + 1, members)


def _source_like(source, span: _Span, text: str, ascii_only: bool) -> Optional[str]:
    """`source` (a cell's) as JSON written the way `span`'s value is in
    `text`, or ``None`` if that can't be told"""
    if isinstance(source, str):
        return json.dumps(source, ensure_ascii=ascii_only)
    items = span.members
    if not items or not source:
        return None
    first = text[span.start + 1:items[0].start]
    between = text[items[0].end:items[1].start] if len(items) > 1 else "," + first
    last = text[items[-1].end:span.end - 1]
    return "[" + first + between.join(json.dumps(s, ensure_ascii=ascii_only) for s in source) + last + "]"


def _patch_sources(text: str, nb: dict, cells) -> Optional[str]:
    """`text`, the notebook's JSON, with the source of each of `cells`
    (indices) replaced by its source in `nb`, and nothing else changed;
    ``None`` if that can't be done exactly"""
    try:
        spans = _locate(text).members["cells"].members
        ascii_only = text.isascii()
        edits = []
        for index in sorted(set(cells)):
            span = spans[index].members["source"]
            old = text[span.start:span.end]
            if _source_like(json.loads(old), span, text, ascii_only) != old:
                return None
            new = _source_like(nb["cells"][index]["source"], span, text, ascii_only)
            if new is None:
                return None
            edits.append((span.start, span.end, new))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    for start, end, new in reversed(edits):
        text = text[:start] + new + text[end:]
    return text if json.loads(text) == nb else None


def migrate_file(path: Path, write: bool = False) -> list:
    """Migrate one notebook file, saving it only if `write`

    Only the sources of the cells that changed are rewritten, so the rest
    of the file stays as it was, byte for byte. If that can't be done, the
    notebook is written in the JSON style it had (Jupyter's, if it isn't
    one :func:`_style` knows).

    :returns: its :class:`Change` list
    """
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    nb = json.loads(text)
    changes = migrate_notebook(nb)
    changed = [c.cell for c in changes if c.after is not None]
    if write and changed:
        out = None if any(c.note for c in changes) else _patch_sources(text, nb, changed)
        if out is None:
            split, step, trailing = _style(text)
            out = _dumps(nb, split, step=step) + trailing
        if crlf:
            out = out.replace("\n", "\r\n")
        path.write_bytes(out.encode("utf-8"))
    return changes


def describe(path, changes) -> str:
    """The changes to one notebook, as a diff of each cell"""
    out = []
    for change in changes:
        where = f"{path}, cell {change.cell}"
        if change.problem:
            out.append(f"{where}: not changed ({change.rule}): {change.problem}\n")
            continue
        if change.note and change.after == change.before:
            out.append(f"{where} ({change.rule}): metadata dropped; {change.note}\n")
            continue
        diff = difflib.unified_diff(
            change.before.splitlines(keepends=True),
            change.after.splitlines(keepends=True),
            f"{where} (before)",
            f"{where} ({change.rule})",
        )
        out.append("".join(line if line.endswith("\n") else line + "\n" for line in diff))
    return "".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kilojoule.migrate",
        description="Rewrite notebooks written for an older kilojoule. Shows the changes unless --write is given.",
    )
    parser.add_argument("notebooks", nargs="+", type=Path, metavar="NOTEBOOK")
    parser.add_argument("--write", action="store_true", help="save the changes to each notebook")
    args = parser.parse_args(argv)
    changed = problems = 0
    for path in args.notebooks:
        try:
            changes = migrate_file(path, write=args.write)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            print(f"{path}: not a notebook ({e})")
            problems += 1
            continue
        sys.stdout.write(describe(path, changes))
        changed += any(c.after is not None for c in changes)
        problems += sum(c.problem is not None for c in changes)
    verb = "changed" if args.write else "would change"
    print(f"{verb} {changed} of {len(args.notebooks)} notebook(s)" + (f"; {problems} cell(s) need rewriting by hand" if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
