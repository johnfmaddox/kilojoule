"""Build a problem's rubric Markdown from its saved notebook

The notebook is read in cell order. Markdown headings give the structure
(the first heading names the problem, ``(a)``-style headings start parts,
other headings start sections); rubric markers in Markdown and code cells
add items to the current part. ``%%kilojoule`` cells contribute their
calculations' LaTeX from the rubric data saved in their outputs (see
:meth:`kilojoule.display.Calculations._rubric_payload`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .. import _magic
from ._frontmatter import yaml_string
from ._markers import (
    cell_hash,
    comment_problems,
    equation_problems,
    find_comments,
    marker_problem,
    neutralize_magics,
    parse_marker,
    scan_code,
)

#: Front-matter value identifying a file written by export_rubric(), which
#: it may later overwrite
GENERATED_BY = "kilojoule.export_rubric"

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*$")
_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
_PART_RE = re.compile(r"^\((?P<label>[A-Za-z0-9]{1,4})\)\s*(?P<rest>.*)$")
_VISIBLE_POINTS_RE = re.compile(
    r"^\[\s*(?P<pts>\d+(?:\.\d+)?)?\s*(?:pts?|points?)?\s*\]\s*", re.I
)
_LIST_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_OPTIONS_ONLY_IN_SHOWCALC = (
    "display options (`hide`, `box`, `emph`, `show=`, `passes=`, `eq:`, `tex.`) work only in %%kilojoule cells"
)


def fmt_points(x: float) -> str:
    """``3.0`` -> ``"3"``, ``1.5`` -> ``"1.5"``"""
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def equation(latex: dict[str, str | bool], display: str) -> tuple[str, bool]:
    """Rubric equation for one calculation's LaTeX stages

    :param latex: ``FormatCalculation.rubric_parts`` (``lhs``, ``mid``,
        ``symbolic``, ``numeric``, ``result``, ``complex``, and ``before``
        and ``after`` from ``tex.`` markers, which start and end it)
    :param display: which stages to show, a combination of ``"snr"``
    :returns: ``(math, multiline)`` -- inline Markdown math, which is an
        ``aligned`` block with one row per stage when all three stages show
        for a complex expression (the same rule ``%%kilojoule`` uses to
        break its own output across lines), or when one has several rows,
        an integral's steps. A stage identical to the one before it, or
        to the last of its rows, is skipped, as ``%%kilojoule`` does.
    """
    from .._showcalc.render import NEXT_ROW, last_row

    chosen, prev = [], None
    for letter, key in (("s", "symbolic"), ("n", "numeric"), ("r", "result")):
        if letter not in display:
            continue
        value = (latex.get(key) or "").strip()
        if not value or value.replace(" ", "") == prev:
            continue
        chosen.append(value)
        prev = last_row(value)
    lhs = (latex.get("lhs") or "").strip()
    mid = latex.get("mid") or ""
    before = f"{latex['before']} " if latex.get("before") else ""
    after = f" {latex['after']}" if latex.get("after") else ""
    if not chosen:
        return f"${before}{lhs}{after}$", False
    if len(chosen) >= 3 and latex.get("complex") or any(NEXT_ROW in c for c in chosen):
        rows = [f"{before}{lhs} &= {mid}{chosen[0]}"] + [f"&= {c}" for c in chosen[1:]]
        return "$\\begin{aligned} " + " \\\\ ".join(rows) + f"{after} \\end{{aligned}}$", True
    return "$" + f"{before}{lhs} = {mid}" + " = ".join(chosen) + f"{after}$", False


def _steps_content(steps, display):
    """An ``if`` statement's or ``for`` loop's item: its "Since" lines,
    equations and text, separated by semicolons

    :param steps: ``{"text": ...}``, ``{"latex": rubric_parts}`` or
        ``{"math": ...}`` (a loop's aligned lines) each
    :param display: the stages each equation shows, as for :func:`equation`
        (not a loop's lines, which show as they did in the notebook)
    :returns: ``(content, multiline)``, multiline if it holds a loop's lines
    """
    content, multiline = "", False
    for step in steps:
        if step.get("latex"):
            text = equation(step["latex"], display)[0]
        elif step.get("math"):
            text = f"$\\begin{{aligned}}[t] {step['math']} \\end{{aligned}}$"
            multiline = True
        else:
            text = _clean_text(step.get("text") or "")
        if not text:
            continue
        if content and not content.endswith(":"):
            content += ";"
        content += (" " if content else "") + text
    return content, multiline


def _content_lines(label, content, multiline=False):
    """An item's lines: ``label: content`` on one line, or for a multi-line
    equation the label on its own line with the equation below it"""
    label = (label or "").strip()
    if label and content and multiline:
        return [f"{label.rstrip(':')}:", content]
    return [_join(label, content)]


def _clean_text(text):
    """A string statement's text as one rubric line: Markdown headings
    (``"### Diffuser"``) become bold, line breaks become spaces"""
    out = []
    for line in str(text).strip().split("\n"):
        line = line.strip()
        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        if heading:
            line = f"**{heading.group(1).strip()}**"
        if line:
            out.append(line)
    return " ".join(out)


def _join(label, content):
    label = (label or "").strip()
    if label and content:
        return f"{label.rstrip(':')}: {content}"
    return label or content or ""


@dataclass
class _Item:
    kind: str  # "points" or "plain"
    points: Optional[float]
    body: str
    where: str
    part: Optional[str] = None  # @part target
    seq: int = 0
    extra: List[str] = field(default_factory=list)  # [+] continuation lines
    container: Optional["_Part"] = None
    values: List[dict] = field(default_factory=list)  # what its lines assigned
    manual: bool = False
    tol: Optional[float] = None
    label: str = ""


@dataclass
class _Part:
    label: str
    title: str
    declared: Optional[float]
    level: int
    where: str
    items: List[_Item] = field(default_factory=list)


@dataclass
class RubricBuild:
    """Result of :func:`build_rubric`

    :ivar markdown: the rubric file's text
    :ivar title: the problem title used
    :ivar parts: ``(label, points)`` for each part, in order
    :ivar total: sum of the parts' points
    :ivar warnings: problems found, as human-readable messages
    :ivar values: the scored items whose lines assigned values, in rubric
        order:
        ``{"item": "a.3", "points", "label", "manual", "tol", "values": [{"target", "find", "record"}]}``,
        ``a.3`` being the score sheet's ``P1.a.3`` without the problem
    """

    markdown: str
    title: str
    parts: list
    total: float
    warnings: list
    values: list = field(default_factory=list)


class _Builder:
    def __init__(self):
        self.title = None
        self.blocks = []  # ("section", text) or _Part, in notebook order
        self.part = None
        self.orphans = []
        self.last = None
        self.seq = 0
        self.labels = []
        self.values = []  # scored items with values, numbered as the score sheet
        self.warnings = []

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    # ---------------------------------------------------------------- items
    def add(self, kind, points, part, body, where, note=None, more=(), values=(), manual=False, tol=None,
            label=""):
        if kind == "append":
            if self.last is None:
                self.warn(f"{where}: [+] has nothing earlier to add to, so it's listed on its own")
                kind = "plain"
            else:
                self.last.extra += [line for line in (body, *more) if line]
                # its values count toward the item it's added to
                self.last.values += list(values)
                self.last.manual = self.last.manual or manual
                if tol is not None:
                    self.last.tol = tol
                return
        if not body and kind == "plain":
            self.warn(f"{where}: [-] marker with nothing to list")
            return
        item = _Item(kind, points, body, where, part=part, seq=self.seq, container=self.part,
                     values=list(values), manual=manual, tol=tol, label=label or body)
        item.extra += [line for line in (*more, note) if line]
        self.seq += 1
        (self.part.items if self.part else self.orphans).append(item)
        self.last = item

    def add_payload_item(self, it, where, offset=0):
        where = f"{where}, line {it['line'] + offset}" if it.get("line") else where
        if it.get("warning"):
            self.warn(f"{where}: {it['warning'].split(': ', 1)[-1]}")
        multiline = False
        if it.get("latex"):
            content, multiline = equation(it["latex"], it.get("display") or "snr")
        elif it.get("math"):
            # a Summary/Quantities block: on its own line, below any label,
            # top-aligned so a list bullet sits on its first row
            content, multiline = f"$\\begin{{aligned}}[t] {it['math']} \\end{{aligned}}$", True
        elif it.get("text") is not None:
            content = _clean_text(it["text"])
        elif it.get("steps"):
            content, multiline = _steps_content(it["steps"], it.get("display") or "snr")
        else:
            content = ""
        body, *more = _content_lines(it.get("label"), content, multiline)
        self.add(it.get("kind"), it.get("points"), it.get("part"), body, where, more=more,
                 values=it.get("values") or (), manual=bool(it.get("manual")), tol=it.get("tol"),
                 label=it.get("label") or "")

    # ------------------------------------------------------------- markdown
    def markdown_cell(self, source, where):
        in_fence = False
        comment = None  # lines of an open multi-line <!-- ... -->
        for line in source.split("\n"):
            if comment is not None:
                if "-->" not in line:
                    comment.append(line)
                    continue
                inner, _, line = line.partition("-->")
                comment.append(inner)
                self.hidden_comment(comment, where)
                comment = None
                if not line.strip():
                    continue
            if line.strip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            closed = _COMMENT_RE.findall(line)
            visible = _COMMENT_RE.sub("", line)
            if "<!--" in visible:
                visible, _, rest = visible.partition("<!--")
                comment = [rest]
            if not visible.strip():
                for c in closed:
                    self.hidden_comment(c.split("\n"), where)
                continue
            markers = self.rubric_markers(closed, where)
            heading = _HEADING_RE.match(visible)
            if heading:
                self.heading(len(heading.group(1)), heading.group(2).strip(), markers, where)
                continue
            text = _LIST_BULLET_RE.sub("", visible).strip()
            for mk in markers:
                # the marker's own text, if any, is a rubric-only note on the item
                self.add(mk.kind, mk.points, mk.part, text, where, note=mk.text)

    def hidden_comment(self, lines, where):
        """A comment on its own line(s): each marker line is a rubric-only
        entry; anything else in it is an ordinary comment"""
        for mk in self.rubric_markers([line.strip() for line in lines], where):
            self.add(mk.kind, mk.points, mk.part, mk.text, where)

    def rubric_markers(self, comments, where):
        """The rubric markers among Markdown comments' texts, warning about
        any that starts like a marker but isn't one, and about display
        options (``[hide]``, ``[3 box]``), which do nothing in Markdown"""
        markers = []
        for text in comments:
            problem = marker_problem(text)
            if problem:
                self.warn(f"{where}: `<!--{text.strip()}-->` is read as an ordinary comment: {problem}")
            mk = parse_marker(text)
            if mk is not None and mk.has_options:
                self.warn(f"{where}: `<!--{text.strip()}-->`: {_OPTIONS_ONLY_IN_SHOWCALC}")
            if mk is not None and mk.kind is not None:
                markers.append(mk)
        return markers

    def heading(self, level, text, markers, where):
        part = _PART_RE.match(text)
        if part:
            label, rest = part.group("label"), part.group("rest")
            declared = None
            visible = _VISIBLE_POINTS_RE.match(rest)
            if visible:
                if visible.group("pts"):
                    declared = float(visible.group("pts"))
                rest = rest[visible.end():]
            title = rest.strip()
            for mk in markers:
                if mk.kind == "points":
                    if declared is not None and mk.points != declared:
                        self.warn(
                            f"{where}: part ({label}) shows [{fmt_points(declared)}] but its "
                            f"hidden marker says [{fmt_points(mk.points)}]; using {fmt_points(mk.points)}"
                        )
                    declared = mk.points
                if mk.text:
                    title = mk.text
            self.new_part(label, title, declared, level, where)
            return
        if self.title is None and not self.blocks and not self.orphans:
            self.title = text  # the first heading names the problem
            return
        if self.part is not None and level > self.part.level:
            # a subheading inside a part stays in that part
            for mk in markers:
                self.add(mk.kind, mk.points, mk.part, f"**{text}**", where)
            return
        if markers:
            self.warn(f"{where}: a marker on the section heading \"{text}\" is ignored")
        self.blocks.append(("section", text))
        self.part = None

    def new_part(self, label, title, declared, level, where):
        if label in self.labels:
            self.warn(f"{where}: part ({label}) appears more than once")
        elif self.labels:
            prev = self.labels[-1]
            expected = None
            if len(prev) == 1 and len(label) == 1 and prev.isalpha() and label.isalpha():
                expected = chr(ord(prev) + 1)
            elif prev.isdigit() and label.isdigit():
                expected = str(int(prev) + 1)
            if expected is not None and label.lower() != expected.lower():
                self.warn(f"{where}: part ({label}) follows ({prev}); is ({expected}) missing?")
        self.labels.append(label)
        part = _Part(label, title, declared, level, where)
        self.blocks.append(part)
        self.part = part

    # ----------------------------------------------------------------- code
    def code_cell(self, cell, where, session_runs, run_hashes):
        source = _source(cell)
        lines = source.split("\n")
        first = next((i for i, line in enumerate(lines) if line.strip()), None)
        if first is None:
            return
        magic = lines[first].strip()
        # line numbers below count from the cell's first line, as editors show them
        offset = first + 1 if magic.startswith("%%") else 0
        body = "\n".join(lines[offset:])
        for row, message in comment_problems(neutralize_magics(body)):
            self.warn(f"{where}, line {row + offset}: {message}")
        if _magic.is_magic_line(magic):
            for row, message in equation_problems(body):
                self.warn(f"{where}, line {row + offset}: {message}")
            digest = cell_hash(body)
            run_hashes.add(digest)
            runs = session_runs.get(digest)
            if not runs:
                runs = [
                    out["metadata"]["kilojoule"]["rubric"]
                    for out in cell.get("outputs", [])
                    if isinstance(out.get("metadata", {}).get("kilojoule"), dict)
                    and out["metadata"]["kilojoule"].get("rubric")
                ]
            if runs:
                if any(run.get("source_sha1") != digest for run in runs):
                    self.warn(
                        f"{where}: the cell was edited after it last ran, so its rubric items "
                        "may be out of date; run it again and save the notebook"
                    )
                for run in runs:
                    for it in run.get("items", []):
                        self.add_payload_item(it, where, offset)
                return
            _, markers = scan_code(body)
            if markers:
                self.warn(
                    f"{where}: has rubric markers but no saved results, so its equations "
                    "are missing; run the cell and save the notebook"
                )
            self.text_markers(markers, where, offset, magic=True)
            return
        for row, text, _ in find_comments(neutralize_magics(body)):
            mk = parse_marker(text)
            if mk is not None and mk.has_options:
                self.warn(f"{where}, line {row + offset}: `#{text.strip()}`: {_OPTIONS_ONLY_IN_SHOWCALC}")
        _, markers = scan_code(neutralize_magics(body))
        self.text_markers(markers, where, offset, magic=False)

    def text_markers(self, markers, where, offset, magic):
        for cm in markers:
            mk = cm.marker
            line_where = f"{where}, line {cm.line + offset}"
            if cm.stmt is not None and not mk.text and not magic:
                self.warn(
                    f"{line_where}: only %%kilojoule cells put equations in the rubric, so this "
                    "item is blank; add a label after the marker or move the line into a %%kilojoule cell"
                )
            self.add(mk.kind, mk.points, mk.part, mk.text, line_where)

    # --------------------------------------------------------------- output
    def resolve_moves(self):
        parts_by_label = {}
        for block in self.blocks:
            if isinstance(block, _Part):
                parts_by_label.setdefault(block.label, block)
        for block in [b for b in self.blocks if isinstance(b, _Part)] + [None]:
            items = block.items if block else self.orphans
            for item in list(items):
                if item.part is None or (block and item.part == block.label):
                    continue
                target = parts_by_label.get(item.part)
                if target is None:
                    self.warn(f"{item.where}: @{item.part} names a part that doesn't exist")
                    continue
                items.remove(item)
                target.items.append(item)
        for block in self.blocks:
            if isinstance(block, _Part):
                block.items.sort(key=lambda it: it.seq)

    def number_values(self, part):
        """Each scored item of `part`, numbered as the score sheet
        numbers it (its scored items in order, from 1), with the values
        its line assigned (none for an item whose line assigns nothing)"""
        scored = [it for it in part.items if it.kind == "points"]
        for k, item in enumerate(scored, start=1):
            self.values.append({
                "item": f"{part.label}.{k}",
                "points": item.points,
                "label": item.label,
                "manual": item.manual,
                "tol": item.tol,
                "values": [{"target": v["target"], "find": bool(v.get("find")), "record": v["value"]}
                           for v in item.values],
            })

    def render(self, title, source_name):
        self.values = []
        self.resolve_moves()
        for item in self.orphans:
            if item.kind == "points":
                self.warn(f"{item.where}: [{fmt_points(item.points)}] comes before any (a)-style part heading")
        out = [
            "---",
            f"title: {yaml_string(title)}",
            "author: student_name",
            f"source: {yaml_string(source_name)}",
            f"generated-by: {GENERATED_BY}",
            "---",
            "",
        ]
        if self.orphans:
            out += [line for item in self.orphans for line in _item_lines(item)] + [""]
        parts = []
        for i, block in enumerate(self.blocks):
            if not isinstance(block, _Part):
                # keep a section only if a part follows before the next section
                following = next(
                    (b for b in self.blocks[i + 1:] if isinstance(b, _Part) or b[0] == "section"), None
                )
                if isinstance(following, _Part):
                    out += [f"#### {block[1]}", ""]
                continue
            scored = [it for it in block.items if it.kind == "points"]
            item_sum = sum(it.points for it in scored)
            if block.declared is not None:
                total = block.declared
                if scored and abs(item_sum - total) > 1e-9:
                    self.warn(
                        f"part ({block.label}): items add up to {fmt_points(item_sum)} "
                        f"but its heading says {fmt_points(total)}"
                    )
            else:
                total = item_sum
                if not scored:
                    self.warn(
                        f"part ({block.label}) has no points: put them in its heading "
                        "(e.g. [10 points]) or mark items"
                    )
            parts.append((block.label, total))
            self.number_values(block)
            heading = f"##### ({block.label}) ( / {fmt_points(total)} )"
            out += [f"{heading} {block.title}".rstrip()]
            if block.items:
                out += [""] + [line for item in block.items for line in _item_lines(item)]
            out += [""]
        return "\n".join(out).rstrip("\n") + "\n", parts


def _item_lines(item):
    points = f"[ / {fmt_points(item.points)}] " if item.kind == "points" else ""
    return [f"- {points}{item.body}".rstrip()] + [f"  {extra}" for extra in item.extra]


def _source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def build_rubric(nb: dict[str, Any], source_name: str, title: str | None = None,
                 session_runs: dict[str, list[dict]] | None = None) -> RubricBuild:
    """Build a problem rubric from a notebook's JSON

    :param nb: the notebook, as loaded from its ``.ipynb`` JSON
    :param source_name: notebook filename, recorded in the front matter
    :param title: problem title; default is the notebook's first heading
        (or `source_name` without its extension if there isn't one)
    :param session_runs: rubric data from cells run in this kernel
        (:data:`kilojoule.rubric._markers.SESSION_RUNS`), preferred over
        what's saved in the notebook for cells whose source matches
    :returns: a :class:`RubricBuild`
    """
    session_runs = session_runs or {}
    builder = _Builder()
    run_hashes = set()
    for n, cell in enumerate(nb.get("cells", []), start=1):
        where = f"cell {n}"
        if cell.get("cell_type") == "markdown":
            builder.markdown_cell(_source(cell), where)
        elif cell.get("cell_type") == "code":
            builder.code_cell(cell, where, session_runs, run_hashes)
    unsaved = [
        digest for digest, runs in session_runs.items()
        if digest not in run_hashes and any(run.get("items") for run in runs)
    ]
    if unsaved:
        builder.warn(
            f"{len(unsaved)} %%kilojoule cell(s) with rubric markers ran in this session but don't "
            "match any cell in the saved notebook (edited or deleted since the last save?); "
            "save the notebook and export again if the rubric looks out of date"
        )
    stem = source_name.rsplit(".", 1)[0]
    title = title or builder.title or stem
    markdown, parts = builder.render(title, source_name)
    return RubricBuild(
        markdown=markdown,
        title=title,
        parts=parts,
        total=sum(points for _, points in parts),
        warnings=builder.warnings,
        values=builder.values,
    )
