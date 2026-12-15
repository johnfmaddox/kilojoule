r"""Rewrite notebooks written for an older kilojoule

kilojoule's syntax may change until version 1.0. Each change that would
break an existing notebook comes with a rule here that rewrites the old
form into the new one::

    python -m kilojoule.migrate NOTEBOOK.ipynb ...           # show the changes
    python -m kilojoule.migrate --write NOTEBOOK.ipynb ...   # make them

Without ``--write`` nothing is changed: the changes are shown as a diff of
each cell. With it, each notebook is saved in the JSON formatting it had.
Outputs are left as they are, so re-run a notebook after migrating it.

The rules:

- ``repeat-flags``: ``%%showcalc --repeat-for "i in comps"`` (or ``-r``)
  ran the cell's code once for each value. The cell becomes a ``for``
  loop, which ``%%showcalc`` shows as each equation once, then a line
  per pass. ``--repeat-n N`` (``-n``) becomes ``for _ in range(N):``.
"""

import argparse
import ast
import difflib
import io
import json
import shlex
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

#: the %%showcalc flags removed in favor of a for loop in the cell
REPEAT_FLAGS = {"--repeat-for": "for", "-r": "for", "--repeat-n": "n", "-n": "n"}


@dataclass
class Rule:
    """A rewrite of one old form

    :ivar name: what the rule is called in messages
    :ivar apply: a code cell's source -> its new source, or ``None`` if
        the rule doesn't apply. Raises :class:`ValueError` for a cell it
        applies to but can't rewrite, saying why.
    """

    name: str
    apply: Callable[[str], Optional[str]]


@dataclass
class Change:
    """A cell a rule rewrote, or couldn't (`problem`)"""

    cell: int
    rule: str
    before: str
    after: Optional[str] = None
    problem: Optional[str] = None


# ------------------------------------------------------------ repeat flags


def repeat_flags(magic_line: str) -> list:
    """The ``%%showcalc`` repeat flags in `magic_line`, as ``[(flag,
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
    as a ``for`` loop over its code

    :raises ValueError: if the cell can't be rewritten (two repeat flags,
        a ``--repeat-for`` value that isn't ``target in iterable``, or
        code that doesn't parse)
    """
    magic_line, newline, body = source.partition("\n")
    if magic_line.split()[:1] != ["%%showcalc"]:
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
    line = shlex.join(["%%showcalc", *others[1:]])
    return f"{line}\n{header}\n{indent_block(code)}{trailing}"


RULES = [Rule("repeat-flags", repeat_to_for)]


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
    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        for rule in RULES:
            before = _source(cell)
            try:
                after = rule.apply(before)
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


def migrate_file(path: Path, write: bool = False) -> list:
    """Migrate one notebook file, saving it only if `write`

    :returns: its :class:`Change` list
    """
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    nb = json.loads(text)
    changes = migrate_notebook(nb)
    if write and any(c.after is not None for c in changes):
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
        changes = migrate_file(path, write=args.write)
        sys.stdout.write(describe(path, changes))
        changed += any(c.after is not None for c in changes)
        problems += sum(c.problem is not None for c in changes)
    verb = "changed" if args.write else "would change"
    print(f"{verb} {changed} of {len(args.notebooks)} notebook(s)" + (f"; {problems} cell(s) need rewriting by hand" if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
