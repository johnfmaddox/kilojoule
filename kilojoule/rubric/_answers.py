"""The values a solution's rubric items record, and the files made from
them

When a marked line of a ``%%kilojoule`` cell runs, its rubric item records
what the line assigns: each target as the solution writes it (``T[2]``,
``Wdot_T``), with :func:`value_record`'s record of its value. The build
then writes, from the saved notebook (:func:`write_answers`):

- **the hash file**, ``.solution_hashes``, with the ``find`` answers
  only, in the format :func:`kilojoule.solution_hash.check_solutions`
  reads: in ``Student/`` (unless checks are ``none``, for an exam) and in
  ``Solution/``, beside the notebooks whose check cells read it;
- **the answers**, ``Instructor/<name>-Answers.toml``, in plain text:
  every scored rubric item, by its ID in the problem's rubric (``a.3``,
  the score sheet's ``P1.a.3`` without the problem), with its points,
  label, ``manual`` and ``tol=``, and each value its line assigned, in
  the units the solution shows. It's never handed out: grading reads it.

A hash is taken from a value's magnitude in base units, rounded to its
significant figures (:func:`kilojoule.solution_hash.hashq`), so a hash
made here from a recorded magnitude is the one ``store_solution`` makes
from the quantity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING
from collections.abc import Collection

if TYPE_CHECKING:
    from ._notebook import RubricBuild

#: the significant figures answers are hashed to (``solution_hash``'s default)
SIGFIGS = 3
#: the answers' name: ``<name>-Answers.toml``
ANSWERS_SUFFIX = "-Answers.toml"
#: the hash file's name
STUDENT_HASHES = ".solution_hashes"
#: significant figures of the values the answers file shows
ANSWER_DIGITS = 6
GENERATED_BY = "kilojoule.rubric.answers"
#: what students get: ``find`` (the answers they're asked for), or ``none``
CHECKS = ("find", "none")
SCHEMA = 1


def value_record(value: Any) -> Optional[dict]:
    """A value as a rubric item records it: ``{"base": magnitude in base
    units (a list for an array), "base_units": ..., "units": its display
    units}``, or ``None`` for a value that isn't a number or a quantity
    (text, an object, a table) or isn't finite"""
    import numpy as np

    from ..units import Quantity

    if isinstance(value, bool):
        return None
    if isinstance(value, Quantity):
        from ..display import _units_text

        try:
            base = value.to_base_units()
        except Exception:  # an offset unit pint won't convert, a symbolic magnitude
            return None
        magnitude = _numbers(base.magnitude)
        if magnitude is None:
            return None
        return {"base": magnitude, "base_units": f"{base.units:~C}", "units": _units_text(value) or ""}
    if isinstance(value, (int, float, np.integer, np.floating, np.ndarray, list, tuple)):
        magnitude = _numbers(value)
        if magnitude is None:
            return None
        return {"base": magnitude, "base_units": "", "units": ""}
    return None


def _numbers(magnitude):
    """A magnitude as JSON numbers (a float, or a list of them), or
    ``None`` if it isn't real numbers or isn't finite. A complex number
    is left to be scored by hand."""
    import numpy as np

    from .. import _complex

    try:
        if _complex.is_complex(magnitude):
            magnitude = _complex.settled(magnitude)
            if _complex.is_complex(magnitude):
                return None
        array = np.asarray(magnitude, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    if array.ndim == 0:
        return float(array)
    return array.tolist()


def _flat(base) -> list:
    if isinstance(base, list):
        return [x for item in base for x in _flat(item)]
    return [base]


def hash_entry(record: dict, sigfigs: int = SIGFIGS) -> dict:
    """A hash file's entry for a recorded value, as
    :func:`kilojoule.solution_hash.store_solution` writes it (an array's
    entry has a hash for each element)"""
    from ..solution_hash import hashq

    values = _flat(record["base"])
    hashes = sorted({str(hashq(v, sigfigs=sigfigs, verbose=False)[0]) for v in values})
    first = sorted({str(hashq(v, sigfigs=1, verbose=False)[0]) for v in values})
    units = record.get("units") or ""
    return {
        "hashes": hashes,
        "first_sigfig_hashes": first,
        "units": f"<Unit('{units}')>" if units else "None",
        "sigfigs": sigfigs,
    }


# ------------------------------------------------------------ the notebook


def find_answers(nb: dict) -> Dict[str, dict]:
    """target -> its record, for every ``find`` answer the notebook's
    ``%%kilojoule`` cells saved (the last one saved, for a target found
    twice)"""
    return _find_entries(nb)[0]


def _find_entries(nb: dict):
    """``(found, missing)``: :func:`find_answers`'s dict, and the targets
    saved without a value (run before values were recorded, or not a
    number)"""
    found, missing = {}, []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            saved = (out.get("metadata") or {}).get("kilojoule")
            if not isinstance(saved, dict):
                continue
            for entry in saved.get("find", []):
                if entry.get("value"):
                    found[entry["target"]] = entry["value"]
                elif entry.get("target"):
                    missing.append(entry["target"])
    return found, [t for t in dict.fromkeys(missing) if t not in found]


@dataclass
class AnswersExport:
    """What :func:`write_answers` wrote

    :ivar answers: the answers file, or ``None`` if it wasn't written
        (asked not to, or the solution has no scored rubric items)
    :ivar hashes: the hash files written
    :ivar items: how many rubric items the answers file has
    :ivar finds: how many ``find`` answers the hash files have
    :ivar warnings: things to look at
    """

    answers: Optional[Path] = None
    hashes: List[Path] = field(default_factory=list)
    items: int = 0
    finds: int = 0
    warnings: List[str] = field(default_factory=list)


def student_hashes(answers: Dict[str, dict], existing: Optional[dict] = None) -> dict:
    """The hash file: the ``find`` answers' entries, added to `existing`
    (a hash file written by hand-written ``store_solutions`` cells, whose
    entries are kept)"""
    out = dict(existing or {})
    for target, record in answers.items():
        out[target] = hash_entry(record)
    return out


# ------------------------------------------------------------ the answers file


def _toml_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)  # a JSON string is a TOML basic string


def _toml_key(text: str) -> str:
    import re

    return text if re.fullmatch(r"[A-Za-z0-9_-]+", text) else _toml_string(text)


def _number(x: float) -> str:
    return f"{x:.{ANSWER_DIGITS}g}"


def _shown(record: dict):
    """A record's magnitude in the units the solution shows: a float or a
    list, or ``None`` if they don't convert"""
    import numpy as np

    from ..units import Quantity

    units = record.get("units") or ""
    if units == (record.get("base_units") or ""):
        return record["base"]
    try:
        # a percentage has units, but no base units
        shown = Quantity(np.asarray(record["base"], dtype=float), record.get("base_units") or "").to(units).magnitude
    except Exception:
        return None
    return shown.tolist() if np.ndim(shown) else float(shown)


def answer_line(target: str, record: dict) -> str:
    """One value's line in the answers file: ``value.Qdot = "1.23 kW"``,
    with its base units in a comment when they differ"""
    key = f"value.{_toml_key(target)}"
    units = record.get("units") or ""
    shown = _shown(record)
    if shown is None:  # shown in base units
        shown, units = record["base"], record.get("base_units") or ""
    if isinstance(shown, list):
        numbers = "[" + ", ".join(_number(x) for x in _flat(shown)) + "]"
        line = f"{key} = {{ value = {numbers}, units = {_toml_string(units)} }}"
    elif units:
        line = f"{key} = {_toml_string(f'{_number(shown)} {units}')}"
    else:
        line = f"{key} = {_number(shown)}"
    base_units = record.get("base_units") or ""
    if base_units and base_units != units and not isinstance(record["base"], list):
        line += f"  # {_number(record['base'])} {base_units}"
    return line


def answers_text(build: RubricBuild, source_name: str, title: str = "") -> str:
    """The answers file's text, from a
    :class:`~kilojoule.rubric._notebook.RubricBuild`"""
    name = title or source_name
    lines = [
        f"# The answers of {name}'s rubric items, for grading (kiloJoule).",
        f"# Made from {source_name} when the problem is built: build it again rather than edit this.",
        "# Never hand it out. An item is the rubric's part and item number (a.3 is the score",
        "# sheet's P1.a.3 in problem 1); each value is what its line assigned, in the solution's units.",
        f"generated_by = {_toml_string(GENERATED_BY)}",
        f"source = {_toml_string(source_name)}",
        f"schema = {SCHEMA}",
    ]
    for item in build.values:
        lines += ["", f"[{_toml_string(item['item'])}]", f"points = {item['points']:g}"]
        if item["label"]:
            lines.append(f"label = {_toml_string(item['label'])}")
        finds = [v["target"] for v in item["values"] if v["find"]]
        if finds:
            lines.append("find = [" + ", ".join(_toml_string(t) for t in finds) + "]")
        if item["manual"]:
            lines.append("manual = true")
        if item["tol"] is not None:
            lines.append(f"tol = {_toml_string(f'{item['tol'] * 100:g}%')}")
        for value in item["values"]:
            if value["record"]:
                lines.append(answer_line(value["target"], value["record"]))
    return "\n".join(lines) + "\n"


def read_answers(path: str | Path) -> Dict[str, dict]:
    """An answers file's items: item ID -> ``{"points", "label", "find"
    (a set of targets), "manual", "tol" (a share, or ``None``), "values"
    (target -> a quantity, a number, or an array)}``"""
    import tomllib

    import numpy as np

    from ..units import Quantity
    from ._markers import parse_tol

    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    items = {}
    for key, entry in data.items():
        if not isinstance(entry, dict):
            continue
        values = {}
        for target, raw in (entry.get("value") or {}).items():
            if isinstance(raw, dict):
                values[target] = Quantity(np.asarray(raw.get("value", []), dtype=float), raw.get("units") or "")
            elif isinstance(raw, str):
                number, _, units = raw.strip().partition(" ")
                values[target] = Quantity(float(number), units.strip() or "")
            else:
                values[target] = float(raw)
        tol = entry.get("tol")
        items[key] = {"points": entry.get("points"), "label": entry.get("label", ""),
                      "find": set(entry.get("find", [])), "manual": bool(entry.get("manual")),
                      "tol": parse_tol(tol) if isinstance(tol, str) else None, "values": values}
    return items


def write_answers(notebook: str | Path, answers: str | Path | None = None, hashes: list[Path] = (),
                  remove: Collection[Path] = (), build: RubricBuild | None = None, title: str = "") -> AnswersExport:
    """Write a solution's answers file and hash files, from
    the notebook as saved

    :param notebook: the solution notebook
    :param answers: the answers file's path (``Instructor/<name>-Answers.toml``),
        or ``None`` to write none
    :param hashes: the folders a hash file (the ``find`` answers'
        ``.solution_hashes``) goes in
    :param remove: folders whose hash file is removed: the student
        version's, when checks are ``none`` (an exam)
    :param build: the notebook's
        :class:`~kilojoule.rubric._notebook.RubricBuild`, if it's been
        built already
    :param title: the problem's title, for the answers file's heading
    :returns: an :class:`AnswersExport`
    """
    from ._notebook import build_rubric

    notebook = Path(notebook)
    nb = json.loads(notebook.read_bytes().decode("utf-8"))
    if build is None:
        build = build_rubric(nb, notebook.name)
    result = AnswersExport()
    if answers is not None:
        path = Path(answers)
        if build.values:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(answers_text(build, notebook.name, title), encoding="utf-8", newline="\n")
            result.answers, result.items = path, len(build.values)
        elif path.is_file():
            path.unlink()  # the solution has no scored items now
    for folder in remove:
        target = Path(folder) / STUDENT_HASHES
        if target.is_file():
            target.unlink()
            result.warnings.append(f"removed {target.parent.name}/{target.name}: checks are none")
    found, missing = _find_entries(nb)
    if missing:
        result.warnings.append(
            f"{len(missing)} find answer(s) have no saved value ({', '.join(missing[:4])}"
            f"{', ...' if len(missing) > 4 else ''}): the notebook was saved before kiloJoule recorded values, "
            "or they aren't numbers. Run it and save it (or build --execute), then build again")
    if not found or not hashes:
        return result
    existing = None
    own = notebook.parent / STUDENT_HASHES
    if own.is_file():
        try:
            existing = json.loads(own.read_text(encoding="utf-8"))
        except ValueError:
            result.warnings.append(f"{own} isn't valid JSON, so its hand-written entries aren't kept")
    content = student_hashes(found, existing)
    for folder in hashes:
        target = Path(folder) / STUDENT_HASHES
        if target.resolve() == own.resolve():
            continue  # never over the hand-written file
        _write_json(target, content)
        result.hashes.append(target)
    result.finds = len(found)
    return result


def _write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
