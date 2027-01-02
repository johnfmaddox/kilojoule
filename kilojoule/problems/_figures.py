"""The labels of a version's drawings

A version is a copy of its problem with other given values, and the
drawings its statement shows are copied with it. A label such as
``m = 0.35 kg`` would then show version A's value. This module writes
the version's values into the labels of SVG drawings:

- **A label that names the given**, ``$T_\\infty$ = 20 °C`` for ``T_inf``,
  is filled when it shows version A's value.
- **Any other label** (``2.0 mm deep``) is filled when the drawing marks
  it with the ID ``given-NAME``: ``gid="given-b"`` on the text in
  matplotlib, the Object ID in Inkscape (or edit the SVG's ``id``). ``given-b-u_m`` marks a label
  with two givens' values, and a number at the end (``given-b-2``) tells
  apart two labels of one given.
- A percentage is the given times 100: ``$\\phi$ = 70%`` for ``phi = 0.70``.
- What's left showing version A's value gets a warning.

The drawing keeps version A's values, as the statement does; nothing in
it is a placeholder. Both kinds of SVG text are read: ``<text>``, and
matplotlib's labels drawn as shapes, each with its text in a comment
above it. Those are drawn again in the same font, size and color.

A PNG or PDF with the drawing's name (a notebook embeds the one, a
worksheet laid out by hand includes the other) is made from the filled
SVG with Inkscape, and pictures embedded in the notebook are replaced.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote

from .._uncertainty import _digits
from ._vary import VERSIONS_FOLDER, Plan, Value, _source, _without_comments

__all__ = ["Drawing", "convert_svg", "fill_svg", "find_inkscape", "version_drawings", "write_drawings"]

#: a figure shown in Markdown, HTML or LaTeX
_FIGURE_RE = re.compile(r"!\[[^\]]*\]\(<?([^)>\s]+)|<img[^>]*?src=[\"']([^\"']+)|"
                        r"\\includegraphics\s*(?:\[[^\]]*\])?\{([^}]+)\}")
#: a number in a label, not one in a subscript, an exponent or a word
_NUMBER_RE = re.compile(r"(?<![\w.{^])[-−]?\d+(?:\.\d+)?(?!\w|\.\d)")
_MARK_RE = re.compile(r"^given-(.+)$")
_MPL_GROUP_RE = re.compile(r'<g id="((?:text_|given-)[^"]*)"')
_MPL_LABEL_RE = re.compile(r'<!-- (?P<text>.*?) -->\s*(?P<open><g style="(?P<style>[^"]*)" '
                           r'transform="translate\((?P<x>[-\d.e]+) (?P<y>[-\d.e]+)\)'
                           r'(?: rotate\((?P<angle>[-\d.e]+)\))? scale\((?P<scale>[-\d.e]+) [-\d.e]+\)">)', re.S)
_TEXT_RE = re.compile(r"<text\b[^>]*>.*?</text>", re.S)
_ID_RE = re.compile(r'\bid="([^"]*)"')
_GREEK = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigmaf sigma tau "
          "upsilon phi chi psi omega").split()
_SYMBOLS = {"∞": r"\infty", "ϵ": r"\epsilon", "ε": r"\varepsilon", "ϕ": r"\phi", "φ": r"\varphi", "ṁ": r"\dotm",
            **{chr(0x3B1 + k): "\\" + n for k, n in enumerate(_GREEK) if n not in ("epsilon", "phi")},
            **{chr(0x391 + k): "\\" + n.capitalize() for k, n in enumerate(_GREEK) if n != "sigmaf"}}


# ------------------------------------------------------------- labels


def _plain(latex: str) -> str:
    """LaTeX (or a label's text) without what doesn't tell one symbol
    from another: fonts, braces, spaces inside math"""
    text = re.sub(r"\$([^$]*)\$", lambda m: " " + re.sub(r"\s+|\\[,;:! ]", "", m.group(1)) + " ", latex)
    text = re.sub(r"\\(?:mathrm|mathit|mathbf|mathsf|text|textrm|operatorname|underline|boldsymbol)\b\s*", "", text)
    for char, name in _SYMBOLS.items():
        text = text.replace(char, name)
    text = text.replace(r"\varepsilon", r"\epsilon").replace(r"\varphi", r"\phi")
    return re.sub(r"[{}]", "", text)


def _symbol(name: str) -> str:
    from ..assignments._worksheet import _target_latex

    return _plain(re.sub(r"\s+", "", _target_latex(name)))


def _follows(before: str, name: str, flat: bool) -> bool:
    """Whether a label's text `before` a number ends with ``SYMBOL =``
    for the given `name`

    :param flat: the text has no subscripts to read (``Ts`` for ``T_s``)
    """
    if before.count("$") % 2:
        before += "$"  # the number is in the math
    text, symbol = _plain(before), _symbol(name)
    if flat:
        text, symbol = text.replace("_", ""), symbol.replace("_", "")
    return re.search(r"(?:^|[\s,;:(])" + re.escape(symbol) + r"\s*=\s*$", text) is not None


def _shown(value: Value, minus: str = "−") -> str:
    """A value as a label writes it, with a true minus sign"""
    return value.shown.replace("-", minus, 1) if isinstance(value.value, float) else value.shown


@dataclass
class _Label:
    """What filling one label gave: its new text (``None``: unchanged),
    the givens filled and those left, each with what follows its number
    (its units), and what's wrong"""

    text: Optional[str] = None
    filled: List[Tuple[str, str]] = field(default_factory=list)
    left: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _after(label: str, end: int) -> str:
    """What follows a number in a label, to compare units"""
    return re.sub(r"\$|\\[,;:! ]|\s|\0", "", label[end:])


def _fill_label(label: str, marked: List[str], a: Dict[str, Value], values: Dict[str, Value],
                flat: bool = False) -> _Label:
    """Write a version's values into a label

    :param label: its text; characters that aren't text (an SVG's tags)
        are ``"\\0"``
    :param marked: the givens its ID names
    :param a: version A's values, of the givens that changed
    :param values: this version's
    """
    result = _Label()
    edits: Dict[Tuple[int, int], Tuple[str, str]] = {}
    shown = _readable(label.replace("\0", ""))
    numbers = [(m.span(), float(m.group().replace("−", "-"))) for m in _NUMBER_RE.finditer(label)]
    percent = {span for span, _ in numbers if _after(label, span[1]).startswith(("%", r"\%"))}

    def named(span, name):
        return _follows(label[:span[0]].replace("\0", ""), name, flat)

    for name, old in a.items():
        if isinstance(old.value, float):
            same = [span for span, x in numbers if math.isclose(x, old.value, rel_tol=1e-12, abs_tol=0.0)
                    or span in percent and math.isclose(x, 100 * old.value, rel_tol=1e-12, abs_tol=0.0)]
            spots = [span for span in same if named(span, name)]
            for span, x in numbers:
                if span not in same and named(span, name):
                    result.warnings.append(f"the label '{shown}' shows {x:g} for {name}, not version A's {old.shown}, "
                                           "so it was left as it is")
        else:
            spots = []
            same = next((found for text in dict.fromkeys([old.shown, old.text]) if (found := [
                m.span() for m in re.finditer(r"(?<!\w)" + re.escape(text) + r"(?!\w)", label, re.I)])), [])
        if name in marked and not spots:
            if len(same) == 1:
                spots = same
            else:
                result.warnings.append(f"the label '{shown}' is marked given-{name}, but " + (
                    f"shows {old.shown} more than once: write its symbol before it" if same else
                    f"doesn't show version A's {old.shown}"))
        for span in spots:
            new = _shown(values[name])
            if span in percent and not math.isclose(dict(numbers)[span], old.value, rel_tol=1e-12, abs_tol=0.0):
                new = _digits.as_text(100 * values[name].value, 6)  # 70% for 0.70
            edits.setdefault(span, (name, new))
        result.left += [(name, _after(label, span[1])) for span in same if span not in spots]
    # a number that's another given's isn't left over
    others = {_after(label, span[1]) for span in edits}
    result.left = [(n, after) for n, after in result.left if after not in others]
    if edits:
        text = label
        for span, (name, new) in sorted(edits.items(), reverse=True):
            text = text[:span[0]] + new + text[span[1]:]
            result.filled.insert(0, (name, _after(label, span[1])))
        result.text = text
    return result


def _readable(label: str) -> str:
    """A label's text for a message"""
    return re.sub(r"\s+", " ", re.sub(r"\$|\\[,;:! ]", " ", label)).strip()


def _marked(ids) -> List[str]:
    """The givens the IDs ``given-NAME`` name"""
    names = []
    for found in map(_MARK_RE.match, ids):
        if found:
            names += [part for part in found.group(1).split("-") if part and not part.isdigit()]
    return names


# ---------------------------------------------------------------- SVG


@dataclass
class FilledSvg:
    """What :func:`fill_svg` did

    :ivar text: the SVG, with the labels filled
    :ivar filled: the givens filled in, in order
    :ivar left: givens whose version A value is still in a label
    :ivar warnings: labels to look at
    """

    text: str
    filled: List[str] = field(default_factory=list)
    left: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def fill_svg(svg: str, a: Dict[str, Value], values: Dict[str, Value]) -> FilledSvg:
    """Write a version's values into an SVG's labels

    :param a: version A's values, name -> value
    :param values: the version's
    """
    changed = {n: v for n, v in a.items() if not v.same(values[n])}
    result = FilledSvg(svg)
    if not changed:
        return result
    edits = []  # (start, end, new text)
    seen = set()
    units: Dict[str, List[str]] = {}
    left: List[Tuple[str, str]] = []

    def note(label: _Label, ids):
        for name in _marked(ids):
            if name not in a and name not in seen:
                result.warnings.append(f"a label is marked given-{name}, but {name} isn't a varied given")
                seen.add(name)
        for name, after in label.filled:
            units.setdefault(name, []).append(after)
        left.extend(label.left)
        result.warnings += label.warnings

    labels = list(_MPL_LABEL_RE.finditer(svg))
    lefts = [round(float(m["x"]), 1) for m in labels if m["angle"] is None]
    for m in labels:
        groups = [g.group(1) for g in _MPL_GROUP_RE.finditer(svg, 0, m.start())][-1:]
        text = html.unescape(m["text"])
        label = _fill_label(text, _marked(groups), changed, values)
        note(label, groups)
        if label.text is not None:
            edits += _redrawn(svg, m, text, label.text, lefts, len(edits))
    for m in _TEXT_RE.finditer(svg):
        ids = _ID_RE.findall(m.group())
        around = re.search(r"<g\b[^>]*>\s*$", svg[:m.start()])
        if around:
            ids += _ID_RE.findall(around.group())
        # the tags and entities masked, so what's found is in the text and at its place in the file
        masked = re.sub(r"<[^>]*>", lambda t: "\0" * len(t.group()), m.group())
        label = _fill_label(masked, _marked(ids), changed, values, flat=True)
        note(label, ids)
        if label.text is not None:
            edits.append((m.start(), m.end(), _unmasked(m.group(), masked, label.text)))
    result.filled = list(units)
    # the same number with other units than the given's own label isn't the given's (0.5 mm, for 0.5 m/s)
    result.left = list(dict.fromkeys(name for name, after in left if name not in units
                                     or any(after.startswith(own) for own in units[name])))
    for start, end, new in sorted(edits, reverse=True):
        result.text = result.text[:start] + new + result.text[end:]
    return result


def _unmasked(raw: str, masked: str, filled: str) -> str:
    """`filled` with the tags `masked` hid put back"""
    tags = iter(t.group() for t in re.finditer(r"<[^>]*>", raw))
    runs = [len(r) for r in re.findall("\0+", masked)]
    out, at = [], 0
    for run, m in zip(runs, re.finditer("\0+", filled)):
        out.append(filled[at:m.start()])
        length = 0
        while length < run:
            tag = next(tags)
            out.append(tag)
            length += len(tag)
        at = m.end()
    return "".join(out) + filled[at:]


def _group_end(svg: str, start: int) -> int:
    """Where the group opening at `start` ends"""
    depth = 0
    for m in re.finditer(r"<g\b[^>]*?(/?)>|</g>", svg[start:]):
        if m.group() == "</g>":
            depth -= 1
        elif not m.group(1):
            depth += 1
        if depth == 0:
            return start + m.end()
    return len(svg)


def _redrawn(svg: str, m, old: str, new: str, lefts: List[float], number: int) -> list:
    """Edits drawing a matplotlib label again with its `new` text, where
    the old one was: starting at the same place when another label starts
    there too (a column of labels), else centered on it"""
    start, end = m.start("open"), _group_end(svg, m.start("open"))
    body = svg[m.end("open"):end - len("</g>")]
    size = abs(float(m["scale"])) * 100
    family, mathset = _fonts(body)
    glyphs = _label_glyphs(new, size, family, mathset, f"kj{number}-")
    width, before = (_label_width(t, size, family, mathset) for t in (new, old))
    x, y, angle = float(m["x"]), float(m["y"]), float(m["angle"] or 0)
    column = m["angle"] is None and lefts.count(round(x, 1)) > 1
    shift = 0.0 if column else (before - width) / 2
    x += shift * math.cos(math.radians(angle))
    y += shift * math.sin(math.radians(angle))
    turn = f" rotate({m['angle']})" if m["angle"] else ""
    # the old group's definitions stay: later labels use its glyphs
    kept = "".join(re.findall(r"<defs>.*?</defs>", body, re.S))
    comment = new.replace("&", "&amp;").replace("<", "&lt;").replace("--", "- -")
    text = (f'<!-- {comment} -->\n    {kept}<g style="{m["style"]}" transform="translate({x:g} {y:g}){turn} '
            f'scale({m["scale"]} -{m["scale"]})">{glyphs}</g>')
    edits = [(m.start(), end, text)]
    # a white backing drawn for the old text, when the new one is wider
    group = [g for g in _MPL_GROUP_RE.finditer(svg, 0, m.start())][-1]
    backing = svg[group.start():m.start()]
    patch = re.search(r'<g id="patch_\d+">', backing)
    if patch and width > before and not turn:
        at = group.start() + patch.start()
        cx, k = float(m["x"]) + before / 2, width / before
        stop = _group_end(svg, at)
        edits.append((at, stop, f'<g transform="translate({cx * (1 - k) + (shift + (width - before) / 2):g} 0) '
                                f'scale({k:g} 1)">{svg[at:stop]}</g>'))
    return edits


def _fonts(body: str) -> Tuple[str, str]:
    """``(family, math fonts)`` a matplotlib label was drawn in, from its
    glyphs' IDs (``LMRoman10-Regular-32``)"""
    import matplotlib.font_manager as fm

    names = list(dict.fromkeys(re.findall(r'xlink:href="#(.+?)-[0-9a-f]+"', body)))
    mathset = "cm" if any(re.match(r"Cm(?:r|mi|sy|ex|bx|tt|ss)\d+", n, re.I) for n in names) else (
        "stix" if any("STIX" in n for n in names) else "dejavusans")
    from .. import fonts

    latin_modern = fonts.register()
    if any(n.startswith("LMRoman") for n in names):
        return latin_modern, "cm"
    known = {re.sub(r"\W", "", f.name): f.name for f in fm.fontManager.ttflist}
    for name in names:
        plain = re.sub(r"\W", "", re.sub(r"-(?:Regular|Roman|Book)$", "", name))
        if plain in known:
            return known[plain], mathset
    return "DejaVu Sans", mathset


def _rc(family: str, mathset: str) -> dict:
    return {"font.family": family, "mathtext.fontset": mathset, "svg.fonttype": "path", "text.usetex": False,
            "axes.unicode_minus": True}


def _label_glyphs(text: str, size: float, family: str, mathset: str, prefix: str) -> str:
    """What matplotlib draws for a label, less its place: the group's
    contents, with the glyphs' IDs starting with `prefix`"""
    import matplotlib
    from matplotlib.figure import Figure

    with matplotlib.rc_context(_rc(family, mathset)):
        figure = Figure(figsize=(8, 1))
        figure.text(0.01, 0.5, text, fontsize=size, gid="given-label")
        out = io.StringIO()
        figure.savefig(out, format="svg")
    svg = out.getvalue()
    m = _MPL_LABEL_RE.search(svg, svg.index('<g id="given-label"'))
    body = svg[m.end("open"):_group_end(svg, m.start("open")) - len("</g>")]
    body = re.sub(r'(<path id=")', rf"\g<1>{prefix}", body)
    return re.sub(r'(xlink:href="#)', rf"\g<1>{prefix}", body)


def _label_width(text: str, size: float, family: str, mathset: str) -> float:
    """A label's width in points"""
    import matplotlib
    from matplotlib import cbook
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    with matplotlib.rc_context(_rc(family, mathset)):
        in_math = bool(cbook.is_math_text(text))
        shown = text if in_math else text.replace(r"\$", "$")
        return text_to_path.get_text_width_height_descent(shown, FontProperties(family=family, size=size), in_math)[0]


# --------------------------------------------------- a version's drawings


@dataclass
class Drawing:
    """An SVG drawing a problem's statement shows, for one version

    :ivar path: the problem's own file
    :ivar svg: what the labels became (:class:`FilledSvg`)
    :ivar embedded: names of the pictures of it embedded in the notebook
    """

    path: Path
    svg: FilledSvg
    embedded: List[str] = field(default_factory=list)

    @property
    def warnings(self) -> List[str]:
        """What to look at, for the version's report"""
        name = self.path.stem
        found = [f"the figure {name}: {w}" for w in self.svg.warnings]
        if self.svg.left:
            left = ", ".join(self.svg.left)
            found.append(f"the figure {name} still shows version A's value of {left}: in the drawing, write its symbol "
                         f"({self.svg.left[0]} = ...) or give the label the ID given-{self.svg.left[0]}, if it's this "
                         "given's")
        return found


def version_drawings(plan: Plan, nb: dict, values: Dict[str, Value]) -> List[Drawing]:
    """The SVG drawings a version's text shows, with their labels filled:
    an SVG, or the one with the name of a PDF or PNG, beside it (in the
    problem's folder, for a picture embedded in the notebook)"""
    embedded: Dict[Path, List[str]] = {}
    for cell in nb.get("cells", []):
        kind = cell.get("cell_type")
        if kind not in ("markdown", "raw"):
            continue
        # a % in Markdown may be a path's %20, not a comment
        text = _without_comments(_source(cell)) if kind == "raw" else re.sub(
            r"<!--.*?-->", " ", _source(cell), flags=re.S)
        for match in _FIGURE_RE.finditer(text):
            name = unquote(next(g for g in match.groups() if g))
            if name.startswith("attachment:"):  # drawn from a file in the folder, usually attachments/
                path = _beside(plan.folder, Path(name[11:]).stem + ".svg")
            elif "://" in name or name.startswith("data:"):
                continue
            else:
                path = plan.folder / name
                path = path.with_suffix(".svg") if path.suffix else path.with_name(path.name + ".svg")
            if path is None or not path.is_file():
                continue
            names = embedded.setdefault(path.resolve(), [])
            if name.startswith("attachment:") and name[11:] not in names:
                names.append(name[11:])
    a = {name: given.a for name, given in sorted(plan.givens.items())}
    return [Drawing(path, fill_svg(path.read_text(encoding="utf-8", errors="replace"), a, values), names)
            for path, names in embedded.items()]


def _beside(folder: Path, name: str) -> Optional[Path]:
    """The problem folder's own file called `name`, in it or a folder of
    its (not one kiloJoule makes)"""
    from ..assignments._layout import GENERATED_FOLDERS

    skip = {VERSIONS_FOLDER, ".ipynb_checkpoints", *GENERATED_FOLDERS}
    return next((p for p in sorted(folder.rglob("*")) if p.name == name
                 and not skip.intersection(p.relative_to(folder).parts)), None)


def drawing_hashes(drawings: List[Drawing], folder: Path) -> Dict[str, str]:
    """Each drawing's path in the problem's folder -> its hash, to tell
    when a version's are out of date"""
    found = {}
    for d in drawings:
        try:
            key = d.path.relative_to(folder.resolve()).as_posix()
        except ValueError:
            continue  # shared with other problems, from outside the folder
        found[key] = hashlib.sha256(d.path.read_bytes()).hexdigest()
    return found


def write_drawings(plan: Plan, nb: dict, folder: Path, drawings: List[Drawing]) -> Tuple[bool, List[str], List[str]]:
    """Write a version's filled drawings into its folder, with the PNG and
    PDF of each that the problem has, and put them in `nb`'s embedded
    pictures

    :returns: ``(changed, unfinished, warnings)``: whether `nb` changed,
        and the drawings whose PNG or PDF couldn't be made
    """
    changed, unfinished, warnings = False, [], []
    for drawing in drawings:
        if not drawing.svg.filled:
            continue
        name = drawing.path.stem
        try:
            target = folder / drawing.path.relative_to(plan.folder.resolve())
        except ValueError:
            warnings.append(f"the figure {name} is outside the problem's folder, so version A's is shown: copy it in")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(drawing.svg.text, encoding="utf-8", newline="\n")
        pictures = [(cell, key) for cell in nb.get("cells", []) for key in cell.get("attachments") or {}
                    if key in drawing.embedded]
        png, pdf = target.with_suffix(".png"), target.with_suffix(".pdf")
        old = png.read_bytes() if png.is_file() else next(
            (base64.b64decode(_joined(cell["attachments"][key]["image/png"])) for cell, key in pictures
             if "image/png" in cell["attachments"][key]), None)
        made: Dict[str, bytes] = {}
        kinds = [k for k, wanted in (("png", old is not None), ("pdf", pdf.is_file())) if wanted]
        if kinds:
            try:
                made = convert_svg(target, kinds, _png_width(old) if old else None)
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                unfinished.append(name)
                warnings.append(f"the figure {name}: its {' and '.join(k.upper() for k in kinds)} still show"
                                f"{'s' * (len(kinds) == 1)} version A's values: {e}")
        for path in (png, pdf):
            if path.is_file() and path.suffix[1:] in made:
                path.write_bytes(made[path.suffix[1:]])
        for cell, key in pictures:
            picture = cell["attachments"][key]
            if "image/png" in picture and "png" in made:
                picture["image/png"] = base64.b64encode(made["png"]).decode("ascii")
                changed = True
            if "image/svg+xml" in picture:
                picture["image/svg+xml"] = base64.b64encode(drawing.svg.text.encode("utf-8")).decode("ascii")
                changed = True
    return changed, unfinished, warnings


def _joined(data) -> str:
    return "".join(data) if isinstance(data, list) else data


def _png_width(data: bytes) -> Optional[int]:
    """A PNG's width in pixels"""
    return int.from_bytes(data[16:20], "big") if data[:8] == b"\x89PNG\r\n\x1a\n" else None


# ----------------------------------------------------------- Inkscape


def find_inkscape() -> Optional[str]:
    """The Inkscape command, on the path or where its installers put it"""
    found = shutil.which("inkscape")
    if found:
        return found
    places = [Path(os.environ[v]) / "Inkscape" / "bin" / "inkscape.exe"
              for v in ("ProgramFiles", "ProgramFiles(x86)") if v in os.environ]
    places.append(Path("/Applications/Inkscape.app/Contents/MacOS/inkscape"))
    return next((str(p) for p in places if p.is_file()), None)


def convert_svg(svg: Path, kinds: List[str], width: Optional[int] = None) -> Dict[str, bytes]:
    """An SVG file as other formats, by Inkscape

    :param kinds: ``png``, ``pdf``
    :param width: the PNG's width in pixels (default: 200 dpi)
    :returns: format -> the file's bytes
    :raises RuntimeError: if Inkscape isn't installed or fails
    """
    command = find_inkscape()
    if command is None:
        raise RuntimeError("install Inkscape (inkscape.org), which makes them from the SVG, and build again")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        source = Path(scratch) / "figure.svg"
        shutil.copyfile(svg, source)
        dpi = 200.0
        inches = _svg_width(source.read_text(encoding="utf-8", errors="replace"))
        if width and inches:
            dpi = width / inches
        done = subprocess.run([command, str(source), f"--export-type={','.join(kinds)}", f"--export-dpi={dpi:.6g}"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        made = {k: source.with_suffix(f".{k}") for k in kinds}
        missing = [k for k, p in made.items() if not p.is_file()]
        if missing:
            raise RuntimeError(f"Inkscape made no {' or '.join(missing)}: "
                               f"{(done.stderr or done.stdout).strip()[-300:] or f'exit code {done.returncode}'}")
        return {k: p.read_bytes() for k, p in made.items()}


def _svg_width(svg: str) -> Optional[float]:
    """An SVG's width in inches, if it says"""
    m = re.search(r'<svg\b[^>]*?\bwidth="([\d.]+)(pt|px|in|mm|cm)?"', svg, re.S)
    if not m:
        return None
    per_inch = {"pt": 72, "px": 96, None: 96, "in": 1, "mm": 25.4, "cm": 2.54}
    return float(m.group(1)) / per_inch[m.group(2)]
