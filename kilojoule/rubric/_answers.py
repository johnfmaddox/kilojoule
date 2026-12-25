"""The values a solution's rubric items record, and the two hash files made
from them (roadmap feature 23, step 1, D136, D137)

When a marked line of a ``%%showcalc`` cell runs, its rubric item records
what the line assigns: each target as the solution writes it (``T[2]``,
``Wdot_T``), with :func:`value_record`'s record of its value. The build
then writes two files from the saved notebook (:func:`write_hashes`):

- **the students' file**, ``.solution_hashes`` beside the student
  version, with the ``find`` answers only, in the format
  :func:`kilojoule.solution_hash.check_solutions` reads;
- **the instructor's file**, ``<name>-Hashes.json`` beside the rubric,
  with every valued rubric item: its ID in the problem's rubric
  (``a.3``, the score sheet's ``P1.a.3`` without the problem), points,
  label, whether it's a ``find`` answer, ``manual`` and ``tol=``, and
  each target's hashes, in the same format, and value. It's never handed
  out: grading reads it (feature 23, steps 2-4).

A hash is taken from a value's magnitude in base units, rounded to its
significant figures (:func:`kilojoule.solution_hash.hashq`), so a hash
made here from a recorded magnitude is the one ``store_solution`` makes
from the quantity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

#: the significant figures answers are hashed to (``solution_hash``'s default)
SIGFIGS = 3
#: the instructor's file's name: ``<name>-Hashes.json``
HASHES_SUFFIX = "-Hashes.json"
#: the students' file's name
STUDENT_HASHES = ".solution_hashes"
#: what students get: ``find`` (the answers they're asked for), or ``none``
CHECKS = ("find", "none")
SCHEMA = 1


def value_record(value) -> Optional[dict]:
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
    ``None`` if it isn't numbers or isn't finite"""
    import numpy as np

    try:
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
    ``%%showcalc`` cells saved (the last one saved, for a target found
    twice)"""
    found = {}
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
    return found


@dataclass
class HashesExport:
    """What :func:`write_hashes` wrote

    :ivar instructor: the instructor's file, or ``None`` if the solution
        has no valued rubric items
    :ivar student: the students' file, or ``None`` if it wasn't written
    :ivar items: how many rubric items the instructor's file has
    :ivar answers: how many ``find`` answers the students' file has
    :ivar warnings: things to look at
    """

    instructor: Optional[Path] = None
    student: Optional[Path] = None
    items: int = 0
    answers: int = 0
    warnings: List[str] = field(default_factory=list)


def hashes_path(rubric: Path) -> Path:
    """The instructor's file beside a rubric: ``<name>-Rubric.md`` ->
    ``<name>-Hashes.json``"""
    rubric = Path(rubric)
    stem = rubric.name[: -len("-Rubric.md")] if rubric.name.endswith("-Rubric.md") else rubric.stem
    return rubric.with_name(stem + HASHES_SUFFIX)


def instructor_hashes(build, source_name: str) -> dict:
    """The instructor's file's content, from a
    :class:`~kilojoule.rubric._notebook.RubricBuild`"""
    items = []
    for item in build.values:
        targets = {}
        for value in item["values"]:
            targets[value["target"]] = {**hash_entry(value["record"]), "value": value["record"],
                                        "find": value["find"]}
        items.append({k: v for k, v in (("item", item["item"]), ("points", item["points"]),
                                         ("label", item["label"]), ("find", any(v["find"] for v in item["values"])),
                                         ("manual", item["manual"]), ("tol", item["tol"]),
                                         ("targets", targets)) if v not in (None, False)})
    return {"schema": SCHEMA, "source": source_name, "sigfigs": SIGFIGS, "items": items}


def student_hashes(answers: Dict[str, dict], existing: Optional[dict] = None) -> dict:
    """The students' file: the ``find`` answers' entries, added to
    `existing` (a hash file written by hand-written ``store_solutions``
    cells, whose entries are kept)"""
    out = dict(existing or {})
    for target, record in answers.items():
        out[target] = hash_entry(record)
    return out


def write_hashes(notebook, rubric=None, student=None, checks: str = "find", build=None) -> HashesExport:
    """Write a solution's two hash files (D137), from the notebook as saved

    :param notebook: the solution notebook
    :param rubric: its rubric's path, beside which the instructor's file
        goes (default: ``<notebook>-Rubric.md`` beside it)
    :param student: the folder the students' file goes in (the student
        version's), or ``None`` to write none
    :param checks: ``find`` writes the students' file; ``none`` writes
        none, and removes one written before (an exam's)
    :param build: the notebook's
        :class:`~kilojoule.rubric._notebook.RubricBuild`, if it's been
        built already
    :returns: a :class:`HashesExport`
    """
    from ._notebook import build_rubric

    if checks not in CHECKS:
        raise ValueError(f"checks={checks!r}: it's one of {', '.join(CHECKS)}")
    notebook = Path(notebook)
    nb = json.loads(notebook.read_bytes().decode("utf-8"))
    if build is None:
        build = build_rubric(nb, notebook.name)
    result = HashesExport()
    rubric = Path(rubric) if rubric is not None else notebook.with_name(f"{notebook.stem}-Rubric.md")
    path = hashes_path(rubric)
    if build.values:
        content = instructor_hashes(build, notebook.name)
        _write_json(path, content)
        result.instructor, result.items = path, len(content["items"])
    elif path.is_file():
        path.unlink()  # the solution has no valued items now
    if student is None:
        return result
    target = Path(student) / STUDENT_HASHES
    answers = find_answers(nb)
    if checks == "none":
        if target.is_file():
            target.unlink()
            result.warnings.append(f"removed {target.name} from the student folder: checks are none")
        return result
    if not answers:
        return result
    existing = None
    own = notebook.parent / STUDENT_HASHES
    if own.is_file() and own.resolve() != target.resolve():
        try:
            existing = json.loads(own.read_text(encoding="utf-8"))
        except ValueError:
            result.warnings.append(f"{own} isn't valid JSON, so its hand-written entries aren't kept")
    _write_json(target, student_hashes(answers, existing))
    result.student, result.answers = target, len(answers)
    return result


def _write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
