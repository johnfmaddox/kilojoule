r"""Check a homework notebook, and make the files to turn in

Before turning a notebook in, it should be run from the top (**Restart and
Run All**), its answers checked, and exported to a file anyone can open.
These two commands do that to a copy, in a fresh kernel::

    kilojoule homework check "HW1.1a.ipynb"
    kilojoule homework export "HW1.1a.ipynb"
    kilojoule homework export "HW1.1a.ipynb" --handwork "HW1 pages.pdf"

or, for every notebook of an assignment, its folder::

    kilojoule homework export "Homework 3"
    kilojoule homework turn-in "Homework 3"

- **check** says which cells stop with an error, and which of the answers
  the notebook can check are right.
- **export** does the same and fills a folder named ``Submission`` beside
  the notebook (in the folder given, for an assignment): the notebook as it
  ran, and its HTML or PDF, with your hand work in it if you give it.
- **turn-in** opens that folder and the web page to upload it to, on Canvas
  for instance. The uploading is yours to do: nothing is sent from here.

What's made and where it's turned in are the course's choice, in its
``kilojoule.toml``::

    [homework]
    format = "pdf"        # "html" (the default), "pdf" or "both"
    turn_in = "https://canvas.example.edu/courses/123/assignments"

    [homework.pages]      # an assignment's own page, by its folder or notebook
    "Homework 3" = "https://canvas.example.edu/courses/123/assignments/456"

A PDF needs LaTeX. ``--format`` overrides it.

The notebook itself is never changed. Save it first: the commands read the
file. ``uv run python -m ...`` uses a course folder's software from any
terminal.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ._uncertainty import _digits

logger = logging.getLogger(__name__)

__all__ = ["check", "export", "turn_in", "Checked", "Exported", "HomeworkError"]

SUBMISSION = "Submission"
FORMATS = {"html": (".html",), "pdf": (".pdf",), "both": (".html", ".pdf")}
_SCHEMA = 1
_MIME = "application/vnd.kilojoule.homework+json"
_COLLECT = "import kilojoule.homework as _kj_homework\n_kj_homework._answers(globals())"
_SKIP_TAG = "kilojoule-not-run"
#: how an answer is, and how the report says it
KINDS = {
    "correct": "right",
    "partial": "close: the first figure is right; check the rounding and units",
    "incorrect": "not right",
    "todo": "still to do",
}


class HomeworkError(RuntimeError):
    """A notebook couldn't be checked or exported; the message says why."""


@dataclass
class Answer:
    """An answer the notebook can check: its `name`, how it is (a key of
    ``KINDS``) and its value as text (``""`` when it's still to do)"""

    name: str
    kind: str
    value: str = ""


@dataclass
class CellProblem:
    """A cell that stopped with an error; `cell` is its number, as the
    brackets beside it say after **Restart and Run All**"""

    cell: int
    line: str
    error: str

    def __str__(self):
        return f"cell [{self.cell}] ({self.line}): {self.error}"


@dataclass
class Checked:
    """What :func:`check` found"""

    notebook: Path
    errors: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    _nb: object = field(default=None, repr=False)

    @property
    def right(self) -> int:
        return sum(a.kind == "correct" for a in self.answers)

    def __str__(self):
        lines = [self.notebook.name]
        if self.errors:
            lines.append(f"  {_count(len(self.errors), 'cell')} stopped with an error:")
            lines += [f"    {e}" for e in self.errors]
        else:
            lines.append("  It runs from the top without an error.")
        if self.answers:
            lines.append(f"  Answers: {self.right} of {len(self.answers)} right")
            names = max(len(a.name) for a in self.answers)
            values = max(len(a.value) for a in self.answers)
            lines += [f"    {a.name:<{names}}  {a.value:<{values}}  {KINDS[a.kind]}" for a in self.answers]
        else:
            lines.append("  It has no answers to check.")
        return "\n".join(lines)


@dataclass
class Exported:
    """What :func:`export` made: `folder` and the `files` in it"""

    folder: Path
    files: list = field(default_factory=list)
    checked: list = field(default_factory=list)
    left_out: list = field(default_factory=list)
    messages: list = field(default_factory=list)

    def __str__(self):
        lines = [str(c) for c in self.checked]
        if self.left_out:
            lines.append("Left out, as you haven't started them:")
            lines += [f"  {p.name}" for p in self.left_out]
        if self.messages:
            lines.append("Look at:")
            lines += [f"  - {m}" for m in self.messages]
        lines.append(f"To turn in, in {self.folder}:")
        lines += [f"  {f.name}" for f in self.files]
        return "\n".join(lines)


def _count(n, what):
    return f"{n} {what}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- notebooks


def _read(path):
    import nbformat

    try:
        return nbformat.read(path, as_version=4)
    except FileNotFoundError:
        raise HomeworkError(f"There's no {path}.") from None
    except Exception as error:
        raise HomeworkError(f"{Path(path).name} can't be read as a notebook: {error}") from None


def _is_started(nb) -> bool:
    """Whether a notebook was changed since it was handed out; ``True`` for
    one kiloJoule didn't make"""
    from .assignments._student import _content_hash

    info = nb.get("metadata", {}).get("kilojoule", {})
    return "cells_sha256" not in info or info["cells_sha256"] != _content_hash(nb)


def _notebooks(path) -> tuple:
    """``(folder, notebooks)``: a notebook and its folder, or a folder and
    the student notebooks in it"""
    path = Path(path).absolute()
    if path.is_dir():
        found = [p for p in sorted(path.rglob("*.ipynb"))
                 if not any(part.startswith(".") or part in (SUBMISSION, "Solution", "Instructor")
                            for part in p.relative_to(path).parts[:-1])
                 and not p.name.startswith(".") and not re.search(r"-Solution$| \(mine( \d+)?\)$", p.stem)]
        if not found:
            raise HomeworkError(f"{path} has no notebooks.")
        return path, found
    if path.suffix != ".ipynb":
        raise HomeworkError(f"{path.name} isn't a notebook or a folder.")
    if not path.exists():
        raise HomeworkError(f"There's no {path}.")
    return path.parent, [path]


def _source_sha(nb) -> str:
    """A fingerprint of a notebook's cells, whatever their outputs"""
    cells = [[c.get("cell_type"), "".join(c.get("source", ""))] for c in nb.get("cells", [])]
    return hashlib.sha256(json.dumps(cells).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- running


def _answers(namespace):
    """In the notebook's kernel, after its last cell: how each answer in
    the notebook's ``.solution_hashes`` is"""
    from .solution_hash import check_solution, read_solution_hashes

    found = []
    for name in read_solution_hashes():
        try:
            value = eval(name, namespace)
        except Exception:
            value = None
        if _is_todo(value):
            found.append({"name": name, "kind": "todo", "value": ""})
            continue
        try:
            _, kind = check_solution(name, value=value, namespace=namespace, single_check=False)
        except Exception as error:
            logger.debug("checking %s: %s", name, error)
            kind = "incorrect"
        found.append({"name": name, "kind": kind or "incorrect", "value": _as_text(value)})

    class Answers:
        def _repr_mimebundle_(self, include=None, exclude=None):
            return {_MIME: found, "text/plain": f"{len(found)} answers"}

    return Answers()


def _is_todo(value):
    from ._showcalc.unknowns import is_unknown
    from .solution_hash import _is_column

    return value is None or value is Ellipsis or is_unknown(value) or _is_column(value)


def _as_text(value):
    from .units import Quantity

    try:
        text = _digits.quantity_text(value, 4) if isinstance(value, Quantity) else _digits.as_text(value, 4)
    except Exception:
        text = str(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _run(path, timeout) -> Checked:
    """Run a copy of a notebook from the top, in its folder"""
    from nbclient import NotebookClient
    import nbformat

    from .rubric._check import _SKIP_RE

    # zmq on Windows: "Proactor event loop does not implement add_reader"
    warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)
    nb = _read(path)
    code = [c for c in nb.cells if c.cell_type == "code"]
    # an export cell (export does that), and what nbclient leaves out by itself
    skipped = [c for c in code if _SKIP_RE.search(c.source) or "skip-execution" in c.metadata.get("tags", [])]
    for cell in skipped:
        cell.metadata["tags"] = [*cell.metadata.get("tags", []), _SKIP_TAG]
    for cell in code:
        if cell not in skipped:
            cell.outputs, cell.execution_count = [], None
    nb.cells.append(nbformat.v4.new_code_cell(_COLLECT))
    # what each cell that failed answered: its error is an output too, but one that
    # comes late, from a cell that was stopped or on a busy computer, is left out
    failed = {}

    def note(cell, cell_index, execute_reply):
        failed[cell_index] = execute_reply["content"]

    # this Python's kernel, whichever one the notebook was last opened with
    client = NotebookClient(nb, kernel_name="python3", timeout=timeout, allow_errors=True, interrupt_on_timeout=True,
                            extra_arguments=["--IPKernelApp.log_level=40"],  # its notes on transport aren't the student's
                            skip_cells_with_tag=_SKIP_TAG, resources={"metadata": {"path": str(path.parent)}},
                            on_cell_error=note)
    before = os.environ.get("KILOJOULE_NOTEBOOK")
    os.environ["KILOJOULE_NOTEBOOK"] = str(path)
    try:
        client.execute()
    except Exception as error:
        raise HomeworkError(f"{path.name} couldn't be run: {type(error).__name__}: {error}") from error
    finally:
        if before is None:
            os.environ.pop("KILOJOULE_NOTEBOOK", None)
        else:
            os.environ["KILOJOULE_NOTEBOOK"] = before
    last = nb.cells.pop()
    for cell in skipped:
        cell.metadata["tags"].remove(_SKIP_TAG)
        if not cell.metadata["tags"]:
            del cell.metadata["tags"]
    checked = Checked(path, _nb=nb)
    replies = {id(nb.cells[index]): reply for index, reply in failed.items() if index < len(nb.cells)}
    for number, cell in enumerate(code, start=1):
        errors = [(out.ename, out.evalue) for out in cell.outputs if out.output_type == "error"]
        if not errors and id(cell) in replies:
            errors = [(replies[id(cell)].get("ename", ""), replies[id(cell)].get("evalue", ""))]
        for name, message in errors:
            line = next((ln.strip() for ln in cell.source.split("\n") if ln.strip() and not ln.startswith("%%")), "")
            error = f"stopped after {timeout} s" if name == "KeyboardInterrupt" else f"{name}: {message}"
            checked.errors.append(CellProblem(cell.execution_count or number, line[:50], error))
    for out in last.outputs:
        for answer in out.get("data", {}).get(_MIME, []):
            checked.answers.append(Answer(**answer))
    return checked


# ---------------------------------------------------------------- what was done, for an editor to show


def _course_says(path):
    """Each ``[homework]`` above a file or folder, nearest first:
    ``(the kilojoule.toml, what it says)``"""
    import tomllib

    from ._params import CONFIG_FILE

    path = Path(path).absolute()
    for folder in (path, *path.parents):
        try:
            said = tomllib.loads((folder / CONFIG_FILE).read_text(encoding="utf-8")).get("homework", {})
        except OSError:
            continue
        except ValueError as error:
            raise HomeworkError(f"{folder / CONFIG_FILE} can't be read: {error}") from None
        if not isinstance(said, dict):
            raise HomeworkError(f"{folder / CONFIG_FILE} can't be read: homework should be a table, [homework]")
        yield folder / CONFIG_FILE, said


def course_format(path: Path) -> str:
    """What the course a file or folder is in takes: ``[homework] format``
    in the nearest ``kilojoule.toml`` that has it, or ``"html"``"""
    for file, said in _course_says(path):
        chosen = said.get("format")
        if chosen is not None:
            if chosen not in FORMATS:
                raise HomeworkError(f"{file}: [homework] format is one of {', '.join(FORMATS)}, not {chosen!r}.")
            return chosen
    return "html"


#: how a course has hand work shown, ``[homework]`` keys that are true or false
SHOWN = ("crop", "remove_background")


def course_shows(path: Path) -> dict:
    """How the course a file or folder is in has hand work shown: ``crop``
    and ``remove_background`` (``[homework]``, the nearest
    ``kilojoule.toml`` that has each), ``False`` without one"""
    found = {}
    for file, said in _course_says(path):
        for key in SHOWN:
            if key in said and key not in found:
                if not isinstance(said[key], bool):
                    raise HomeworkError(f"{file}: [homework] {key} is true or false, not {said[key]!r}.")
                found[key] = said[key]
    return {key: found.get(key, False) for key in SHOWN}


def is_web_page(value: str | int) -> bool:
    """Whether a value is an address that's safe to open: a web page's, not
    a program's or a file's"""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(value)
        return parts.scheme in ("https", "http") and bool(parts.hostname) and not re.search(r"[\s\x00-\x1f]", value)
    except (TypeError, ValueError, AttributeError):
        return False


def turn_in_page(path: str | Path) -> dict[str, str | bool] | None:
    """Where a notebook or an assignment's folder is turned in

    An assignment's own page, ``[homework.pages]``, is found by the
    notebook's name or that of a folder it's in, the nearest first; without
    one, it's the course's, ``[homework] turn_in``.

    :returns: ``{"url", "own"}``, with whether it's the assignment's own
        page, or ``None`` when the course doesn't say
    """
    path = Path(path).absolute()
    course = None
    for file, said in _course_says(path):
        pages = said.get("pages", {})
        if not isinstance(pages, dict):
            raise HomeworkError(f"{file}: [homework.pages] is a table of web addresses, by assignment.")
        pages = {str(name).casefold(): url for name, url in pages.items()}
        inner = [path.stem if path.suffix == ".ipynb" else path.name,
                 *(p.name for p in path.parents if p.is_relative_to(file.parent) and p != file.parent)]
        name = next((n for n in inner if n.casefold() in pages), None)
        found = pages[name.casefold()] if name is not None else None
        where = f'[homework.pages] "{name}"' if name is not None else "[homework] turn_in"
        if found is None and course is None:
            course = found = said.get("turn_in")
        if found is not None and not is_web_page(found):
            raise HomeworkError(f"{file}: {where} should be a web address, https://..., not {found!r}.")
        if name is not None:
            return {"url": found, "own": True}
    return {"url": course, "own": False} if course else None


def _no_pdf():
    """Why a PDF can't be made on this computer, or ``None``"""
    from .export._pdf import find_pandoc, pick_latex_engine

    try:
        pick_latex_engine()
    except RuntimeError:
        return ("LaTeX isn't installed, or isn't on the PATH: MiKTeX on Windows, MacTeX on a Mac, TeX Live on Linux. "
                "If you've just installed it, open a new terminal, or restart the program you work in.")
    try:
        find_pandoc()
    except RuntimeError as error:
        return str(error).replace("export_pdf()", "It")
    return None


def _record_path(notebook):
    # Jupyter's own folder for its copies: git, publishing and exports leave it out
    notebook = Path(notebook)
    return notebook.parent / ".ipynb_checkpoints" / f"{notebook.stem}.kilojoule-homework.json"


def _record(notebook) -> dict:
    try:
        data = json.loads(_record_path(notebook).read_text(encoding="utf-8"))
        return data if data.get("schema") == _SCHEMA else {}
    except (OSError, ValueError):
        return {}


def _keep(notebook, **what):
    path = _record_path(notebook)
    try:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({**_record(notebook), "schema": _SCHEMA, **what}, indent=1) + "\n", encoding="utf-8")
    except OSError as error:  # a read-only folder: only the editor's marks are lost
        logger.debug("not recorded: %s", error)


def _now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def _keep_check(checked, sha):
    _keep(checked.notebook, check={"source": sha, "when": _now(), "errors": len(checked.errors),
                                   "right": checked.right, "answers": len(checked.answers)})


def _handwork_mark(handwork):
    if not handwork:
        return None
    path = Path(handwork).absolute()
    return {"path": str(path), "modified": path.stat().st_mtime if path.exists() else None}


def status(notebook: str | Path, handwork: Path | None = None, format: str | None = None) -> dict:
    """What was done with a notebook, and whether it has changed since: for
    an editor to show, with nothing run

    :returns: ``name``, ``started``; ``check`` (``None`` if it never was, or
        its ``errors``, ``right``, ``answers``, ``when`` and whether it's
        ``current``); ``export`` (likewise, with ``folder`` and ``files``);
        ``assignment``, the folder whose notebooks are turned in together
        (``None`` for a notebook by itself); ``format``, `format` or what
        the course takes; ``trouble``, why that can't be made on this
        computer (``None`` if it can); and ``turn_in``, where it goes
        (:func:`turn_in_page`)
    """
    notebook = Path(notebook).absolute()
    format = format or course_format(notebook)
    nb = _read(notebook)
    sha, record = _source_sha(nb), _record(notebook)
    checked, exported = record.get("check"), record.get("export")
    if checked:
        checked = {**checked, "current": checked["source"] == sha}
    if exported:
        files = [Path(exported["folder"]) / name for name in exported["files"]]
        exported = {**exported, "current": exported["source"] == sha and all(f.exists() for f in files)
                    and exported.get("handwork") == _handwork_mark(handwork)
                    and {f.suffix for f in files} >= set(FORMATS[format])}
    assignment = _assignment(notebook)
    return {"name": notebook.stem, "started": _is_started(nb), "check": checked, "export": exported,
            "assignment": str(assignment) if assignment else None, "format": format,
            "trouble": _no_pdf() if ".pdf" in FORMATS[format] else None, "turn_in": turn_in_page(notebook)}


def _assignment(notebook):
    """The assignment folder a notebook was handed out in: it has the
    assignment's worksheet, and a folder for each problem"""
    for folder in list(notebook.parent.parents)[:3]:  # HW3/[Version B/]Fin/Student/Fin.ipynb
        if any(folder.glob("*-Worksheet.pdf")) and not any(folder.glob("*.ipynb")):
            try:
                return folder if len(_notebooks(folder)[1]) > 1 else None
            except HomeworkError:
                return None
    return None


# ---------------------------------------------------------------- the commands


def check(path: str | Path, *, timeout: float = 300, quiet: bool = False) -> list[Checked]:
    """Run a copy of a notebook from the top, and check its answers

    The notebook itself isn't changed.

    For a homework notebook with part (a) done and part (b) still to
    do::

        from kilojoule.homework import check
        found = check("HW 3.2 Cooling a plate.ipynb")    # prints the notebook's name, and:
        #   It runs from the top without an error.
        #   Answers: 1 of 2 right
        #     h_bar      7.827 W/K/m²  right
        #     Qdot_conv                still to do
        found[0].right    # 1

    :param path: the notebook, or a folder of them
    :param timeout: how many seconds a cell may take
    :param quiet: ``True`` doesn't print what it found
    :returns: what it found, for each notebook
    :raises HomeworkError: when a notebook can't be read or run
    """
    folder, notebooks = _notebooks(path)
    done = []
    for notebook in notebooks:
        if len(notebooks) > 1 and not _is_started(_read(notebook)):
            if not quiet:
                print(f"{notebook.name}\n  You haven't started it.")
            continue
        checked = _run(notebook, timeout)
        _keep_check(checked, _source_sha(checked._nb))
        done.append(checked)
        if not quiet:
            print(checked)
    return done


def export(path: str | Path, *, handwork: str | Path | None = None, format: str | None = None,
           show_code: bool = False, timeout: float = 300, quiet: bool = False, crop: bool | None = None,
           remove_background: bool | None = None, style: str | None = None) -> Exported:
    """Run a copy of a notebook from the top, check its answers, and make
    the files to turn in

    They go in a folder named ``Submission``: the notebook as it ran, and
    a web page or a PDF of it.

    For one notebook, and then for it with the pages of the homework's
    worksheet that were written on and scanned::

        from kilojoule.homework import export
        made = export("HW 3.2 Cooling a plate.ipynb")    # prints what check() does, and the files it made
        [file.name for file in made.files]    # ['HW 3.2 Cooling a plate.ipynb', 'HW 3.2 Cooling a plate.html']
        made = export("HW 3.2 Cooling a plate.ipynb", handwork="HW 3 pages.pdf")    # this problem's pages go in

    :param path: the notebook; or a folder of them, for an assignment,
        whose files all go in one ``Submission`` folder. Notebooks that
        haven't been started are left out
    :param handwork: a PDF of the hand work on the worksheet, to put in
        with each part's calculation
    :param format: ``"html"``, ``"pdf"`` or ``"both"`` (default: what the
        course takes, or ``"html"``)
    :param show_code: ``True`` shows the cells' code
    :param timeout: how many seconds a cell may take
    :param quiet: ``True`` doesn't print what it did
    :param crop: whether to show only the parts of the hand work's pages
        with writing on them (default: what the course says, or no)
    :param remove_background: whether to leave out the worksheet's grid
        and print, from pages written on in a PDF (default: what the course
        says, or no)
    :param style: how the web page and the PDF look: ``"current"``,
        ``"report"``, ``"publication"`` or another style
        :func:`~kilojoule.export.export_html` takes (default: what the
        notebook's or the course's ``display.export_style`` setting says)
    :returns: the folder, and the files in it
    :raises HomeworkError: when there's nothing to turn in, `style` isn't
        a style, or a notebook can't be read, run or exported
    """
    if style is not None:
        from .export._style import export_style

        try:
            style = export_style(style)
        except ValueError as error:
            raise HomeworkError(str(error)) from None
    if format is not None and format not in FORMATS:
        raise HomeworkError(f"format is one of {', '.join(FORMATS)}, not {format!r}.")
    folder, notebooks = _notebooks(path)
    asked, format = format, format or course_format(folder)
    shown = {**course_shows(folder), **{k: v for k, v in zip(SHOWN, (crop, remove_background)) if v is not None}}
    if handwork is not None and not Path(handwork).is_file():
        raise HomeworkError(f"There's no hand work at {handwork}.")
    handwork = None if handwork is None else Path(handwork).absolute()
    if ".pdf" in FORMATS[format]:
        trouble = _no_pdf()
        if trouble:
            raise HomeworkError(f"{'A PDF' if asked else 'Your course takes a PDF, which'} can't be made here yet. {trouble}\n"
                                "--format html makes a page instead, which needs nothing installed.")
    result = Exported(folder / SUBMISSION)
    if len(notebooks) > 1:
        result.left_out = [n for n in notebooks if not _is_started(_read(n))]
        notebooks = [n for n in notebooks if n not in result.left_out]
        if not notebooks:
            raise HomeworkError(f"You haven't started any of the notebooks in {folder}.")
    names = [n.name.casefold() for n in notebooks]
    twice = next((n for n in notebooks if names.count(n.name.casefold()) > 1), None)
    if twice is not None:
        raise HomeworkError(f"{folder} has two notebooks named {twice.name} with your work in them. "
                            "Export the one to turn in by itself.")
    for notebook in notebooks:
        checked = _run(notebook, timeout)
        sha = _source_sha(checked._nb)
        _keep_check(checked, sha)
        result.checked.append(checked)
        files, messages = _write(checked, result.folder, handwork, format, show_code, shown, style)
        result.files += files
        result.messages += [f"{notebook.name}: {m}" for m in messages]
        _keep(notebook, export={"source": sha, "when": _now(), "folder": str(result.folder),
                                "files": [f.name for f in files], "handwork": _handwork_mark(handwork)})
    if not quiet:
        print(result)
    return result


def turn_in(path: str | Path, *, show: bool = True, quiet: bool = False) -> tuple[list[Path], str]:
    """Open the folder of files to turn in, and the page to upload them
    to

    Nothing is uploaded: you do that on the page, signed in as yourself.

    After :func:`export` has made the files::

        from kilojoule.homework import turn_in
        files, page = turn_in("HW 3.2 Cooling a plate.ipynb")    # lists the files, opens their folder and the page
        [file.name for file in files]    # ['HW 3.2 Cooling a plate.html', 'HW 3.2 Cooling a plate.ipynb']
        page                             # the page's address, as the course gives it

    :param path: the notebook, or the assignment's folder, as
        :func:`export` was given it
    :param show: ``False`` only says where they are
    :param quiet: ``True`` doesn't print them
    :returns: the files, and the page's address
    :raises HomeworkError: when the files haven't been made, or something
        has changed since, or the course doesn't say where they go
    """
    folder, notebooks = _notebooks(path)
    made = folder / SUBMISSION
    files = sorted(f for f in made.iterdir() if f.is_file()) if made.is_dir() else []
    path = Path(path)
    again = f'kilojoule homework export "{path}"'
    if not files:
        raise HomeworkError(f"The files to turn in haven't been made yet:\n  {again}")
    names = {f.name for f in files}
    started = [n for n in notebooks if len(notebooks) == 1 or _is_started(_read(n))]
    late = []
    for notebook in started:
        record = _record(notebook).get("export") or {}
        if (notebook.name not in names or record.get("source") != _source_sha(_read(notebook))
                or Path(record.get("folder", "")) != made):
            late.append(notebook.name)
    if late:
        raise HomeworkError(f"The files to turn in are older than your work in {', '.join(late)}. Make them again:\n  {again}")
    page = turn_in_page(path)
    if page is None:
        raise HomeworkError(f"Your course's kilojoule.toml doesn't say where to turn this in. The files are in {made}.")
    if not quiet:
        print("Upload these files:")
        for file in files:
            print(f"  {file.name}")
        print(f"from  {made}\nto    {page['url']}" + ("" if page["own"] else "\n(the course's page: find the assignment there)"))
    if show:
        import webbrowser

        _open_folder(made)
        webbrowser.open(page["url"])
    return files, page["url"]


def _open_folder(folder):
    import subprocess

    try:
        if sys.platform == "win32":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as error:  # no desktop: it has been printed
        logger.debug("not opened: %s", error)


def _write(checked, folder, handwork, format, show_code, shown, style=None):
    """The files for one notebook, in `folder`: ``(files, messages)``"""
    import nbformat

    from .export import export_html, export_pdf

    notebook = checked.notebook
    folder.mkdir(exist_ok=True)
    files = [folder / notebook.name]
    nbformat.write(checked._nb, files[0])
    # exported from beside the notebook, where its pictures are, under a name of its own
    copy = notebook.with_name(f"{notebook.stem}.kj-export.ipynb")
    options = {"handwork": handwork, "show_code": show_code, "style": style}
    if handwork is not None:
        from .assignments._handwork import handwork_map

        options.update(shown)
        try:
            options["page_map"] = handwork_map(notebook, checked._nb, handwork)
        except Exception as error:  # pypdf's own, for a file that isn't a PDF, or a missing pypdf
            raise HomeworkError(f"The hand work, {handwork.name}, can't be read as a PDF: {error}") from error
    shutil.copyfile(files[0], copy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        try:
            for suffix in FORMATS[format]:
                out = folder / f"{notebook.stem}{suffix}"
                if suffix == ".pdf":
                    export_pdf(filename=copy, output=out, **options)
                else:
                    made = copy.with_suffix(".html")
                    made.unlink(missing_ok=True)
                    export_html(filename=copy, embed_images=True, **options)
                    if not made.exists():
                        raise HomeworkError(f"{notebook.name}: nbconvert made no HTML.")
                    text = made.read_text(encoding="utf-8")
                    out.write_text(re.sub(r"<title>.*?</title>", lambda m: f"<title>{_html(notebook.stem)}</title>", text,
                                          count=1, flags=re.S), encoding="utf-8")
                    made.unlink()
                files.append(out)
        except PermissionError as error:
            raise HomeworkError(f"{Path(error.filename or folder).name} can't be replaced. Close it, if it's open in "
                                "another program, and try again.") from None
        except (RuntimeError, OSError, ValueError, ImportError) as error:
            if isinstance(error, HomeworkError):
                raise
            raise HomeworkError(f"{notebook.name} couldn't be exported: {error}") from error
        finally:
            copy.unlink(missing_ok=True)
    messages = [re.sub(r"^export_(html|pdf)\(handwork=\.\.\.\): ", "", str(w.message)).replace(copy.name, notebook.name)
                for w in caught if issubclass(w.category, UserWarning)
                and not issubclass(w.category, (DeprecationWarning, FutureWarning))]
    return files, list(dict.fromkeys(messages))


def _html(text):
    import html

    return html.escape(text)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="kilojoule homework",
                                     description="Check a homework notebook, and make the files to turn in.",
                                     epilog="The notebook itself is never changed. Save it first.")
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="run a copy from the top and check its answers")
    exporting = commands.add_parser("export", help="the same, and fill a Submission folder with what to turn in")
    for command in (checking, exporting):
        command.add_argument("path", metavar="NOTEBOOK", help="the notebook, or an assignment's folder")
        command.add_argument("--timeout", type=int, default=300, metavar="SECONDS",
                             help="the longest a cell may take (default: 300)")
    exporting.add_argument("--handwork", metavar="PDF", help="your hand work on the worksheet, to put in with it")
    exporting.add_argument("--crop", action=argparse.BooleanOptionalAction, default=None,
                           help="show only the parts of your hand work's pages with writing on them (default: what the "
                                "course says, or the whole pages)")
    exporting.add_argument("--remove-background", action=argparse.BooleanOptionalAction, default=None,
                           help="leave out the worksheet's grid and print, if you wrote on its PDF (default: what the "
                                "course says, or no)")
    exporting.add_argument("--format", choices=tuple(FORMATS),
                           help="what to make (default: what the course takes, or html; a PDF needs LaTeX)")
    exporting.add_argument("--code", action="store_true", help="show the cells' code")
    exporting.add_argument("--export-style", metavar="STYLE",
                           help="how it looks: current (as the notebook does), report (in black) or publication "
                                "(in black, with no boxes) (default: what the notebook says)")
    turning = commands.add_parser("turn-in", help="open the Submission folder and the page to upload it to")
    turning.add_argument("path", metavar="NOTEBOOK", help="the notebook, or the assignment's folder")
    turning.add_argument("--no-open", action="store_true", help="only say where they are")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.command != "turn-in":
        print("Running a copy from the top...", flush=True)
    try:
        if args.command == "turn-in":
            turn_in(args.path, show=not args.no_open)
        elif args.command == "check":
            check(args.path, timeout=args.timeout)
        else:
            export(args.path, handwork=args.handwork, format=args.format, show_code=args.code, timeout=args.timeout,
                   crop=args.crop, remove_background=args.remove_background, style=args.export_style)
    except HomeworkError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
