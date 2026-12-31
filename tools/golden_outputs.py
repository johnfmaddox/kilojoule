"""
    golden_outputs
    ~~~~~~~~~~~~~~
    Golden-output tests: record what a set of notebooks displays
    (the LaTeX from ``%%kilojoule``, ``Summary``, state tables, ...) and
    check that later versions of kilojoule display the same thing, or
    differ only where a change was meant.

    The recorded set (the *corpus*) is a folder of JSON files, one per
    notebook, each holding a snapshot of the notebook's code cells and
    what each cell displayed. The repository has no corpus: record one from
    notebooks of your own that use kiloJoule. It's kept outside the
    repository, so notebooks with worked solutions or data that can't be
    shared can be in it. The folder is ``$KILOJOULE_GOLDEN_DIR``, or
    ``golden-outputs`` next to the repository.

    Commands::

        python tools/golden_outputs.py record --from PATH [PATH ...] [--root FOLDER]
        python tools/golden_outputs.py check [--core] [NAME ...]
        python tools/golden_outputs.py update [NAME ...]
        python tools/golden_outputs.py select [--core-seconds 500]
        python tools/golden_outputs.py stats

    ``record`` replays every notebook under the given folders that uses
    ``%%kilojoule`` (twice, to find output that changes from run to run),
    and writes the ones whose ``%%kilojoule`` cells all run to the corpus.
    It then marks a *core* subset for routine test runs (``select``):
    chosen greedily for the most syntax, functions, ``%%kilojoule`` flags
    and imports covered per second of replay time.
    ``check`` replays the corpus and reports differences, as
    ``tests/test_golden_outputs.py`` does. ``update`` re-records the
    outputs of a changed notebook after a change that was meant, keeping
    its code snapshot.

    Each replay runs in a fresh Python process, so nothing carries over
    between notebooks, inside an IPython shell with no kernel, from a
    temporary working folder with an empty ``student/`` folder in it (a
    solution notebook may copy diagrams and solution hashes there). As
    Jupyter's inline backend does, figures are closed after each cell, so
    a cell's ``plt.plot`` starts a new figure. The ``kilojoule.toml``
    files above a notebook are kept in its entry (``settings``) and put
    back above the replay's working folder, so a profile the notebook
    names is found as it is in Jupyter; the user's own settings file is
    never read. Writing into the folders
    the notebooks came from is blocked, and
    ``export_html``/``export_pdf``/``export_rubric``,
    ``name_and_date`` and ``Image`` are replaced with stand-ins that do
    nothing. Images and plain-text output aren't recorded. Folders named
    ``FERPA`` (after the US law on student records) are never read, so
    students' work can't end up in the corpus.
"""

import argparse
import ast
import builtins
import concurrent.futures
import contextlib
import datetime
import difflib
import hashlib
import io
import json
import os
import re
import functools
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

FORMAT_VERSION = 1
CORPUS_ENV = "KILOJOULE_GOLDEN_DIR"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO.parent / "golden-outputs"
NOTEBOOKS_DIR = "notebooks"
SETTINGS_FILE = "kilojoule.toml"

# outputs recorded, in this order; plain text only when there's nothing else
RECORDED_MIMES = ("text/latex", "text/markdown", "text/html")
NEVER_READ = {"FERPA"}
SKIPPED_DIRS = {".ipynb_checkpoints", ".venv", "site-packages", "__pycache__"}

# magics kept when snapshotting a cell; every other magic line is dropped,
# and a cell with any other cell magic is skipped
#: the names of kiloJoule's cell magic: ``%%kilojoule``, its short form and
#: its name until 0.7.0 (kilojoule._magic.NAMES; written out so reading a
#: notebook needs no kiloJoule)
MAGIC_NAMES = ("kilojoule", "kj", "showcalc")
KEPT_LINE_MAGICS = {*MAGIC_NAMES, "load_ext", "autoreload", "precision", "config"}
KEPT_CELL_MAGICS = {*MAGIC_NAMES}
_MAGIC_LINE = re.compile(r"^\s*%(\w+)")
_CELL_MAGIC = re.compile(r"^\s*%%(\w+)")
_SHELL_LINE = re.compile(r"^\s*!")
_KILOJOULE_CELL = re.compile(r"\s*%%(?:" + "|".join(MAGIC_NAMES) + r")(?=\s|\Z)")


def is_kilojoule_cell(source):
    """Whether a cell starts with kiloJoule's cell magic, under any of its names"""
    return _KILOJOULE_CELL.match(source) is not None


def corpus_dir():
    """The corpus folder: ``$KILOJOULE_GOLDEN_DIR``, else ``golden-outputs``
    next to the repository"""
    return Path(os.environ.get(CORPUS_ENV) or DEFAULT_CORPUS)


# ---------------------------------------------------------------- snapshots


def clean_source(source):
    """A code cell's source as the replay runs it, or ``None`` to skip the
    cell: shell lines (``!pip ...``) and magics other than the kept ones
    are dropped"""
    first = source.lstrip().split("\n", 1)[0]
    m = _CELL_MAGIC.match(first)
    if m and m.group(1) not in KEPT_CELL_MAGICS:
        return None
    lines = []
    for line in source.split("\n"):
        if _SHELL_LINE.match(line):
            continue
        m = _MAGIC_LINE.match(line)
        if m and not line.lstrip().startswith("%%") and m.group(1) not in KEPT_LINE_MAGICS:
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return cleaned if cleaned.strip() else None


def snapshot_cells(notebook_path):
    """The code cells of a notebook, cleaned for replay

    :returns: list of source strings
    """
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        cleaned = clean_source(source)
        if cleaned is not None:
            cells.append(cleaned)
    return cells


def settings_files(notebook_path):
    """The settings files (``kilojoule.toml``) a notebook's ``kj.setup()``
    finds, in its folder and each folder above it, nearest first, as text.
    An entry keeps them, and its replay puts them back above the folder it
    runs in, so a profile the notebook names (``profile="me325"``) is
    found then too"""
    folder = Path(notebook_path).resolve().parent
    return [(d / SETTINGS_FILE).read_text(encoding="utf-8")
            for d in (folder, *folder.parents) if (d / SETTINGS_FILE).is_file()]


def entry_name(notebook_path, root):
    """A short, stable file name for a notebook's corpus entry"""
    rel = Path(notebook_path).resolve().relative_to(Path(root).resolve().parent)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", rel.with_suffix("").as_posix()).strip("-")
    digest = hashlib.sha1(rel.as_posix().encode()).hexdigest()[:6]
    return f"{slug[-80:].lstrip('-')}-{digest}"


def find_notebooks(paths, root=None):
    """Notebooks that contain a ``%%kilojoule`` cell: the notebook files in
    `paths` and those in the folders under them, sorted; never anything
    inside a ``FERPA`` folder

    :param root: the folder entries are named from (see :func:`entry_name`)
        and that replays may not write into (Default value = None: each
        folder in `paths`, or a file's own folder)
    :returns: list of (notebook path, root) pairs
    """
    found = []
    for given in paths:
        given = Path(given).resolve()
        if NEVER_READ & set(given.parts):
            continue
        if given.is_file():
            found.append((given, Path(root).resolve() if root else given.parent))
            continue
        folder_root = Path(root).resolve() if root else given
        for dirpath, dirnames, filenames in os.walk(given):
            dirnames[:] = sorted(
                d for d in dirnames if d not in NEVER_READ and d not in SKIPPED_DIRS
            )
            if NEVER_READ & set(Path(dirpath).parts):
                continue
            for name in sorted(filenames):
                if not name.endswith(".ipynb"):
                    continue
                path = Path(dirpath) / name
                try:
                    if re.search(r"%%(?:" + "|".join(MAGIC_NAMES) + r")\b", path.read_text(encoding="utf-8")):
                        found.append((path, folder_root))
                except (OSError, UnicodeDecodeError):
                    pass
    return found


def _parse(code):
    """``ast.parse`` without the SyntaxWarnings notebooks trigger
    (a LaTeX command such as ``\\mathrm`` in a non-raw string)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(code)


def _features(cells):
    """What a notebook exercises, for choosing a small set that covers a
    lot: the syntax in its ``%%kilojoule`` statements (node types,
    operators, called functions and methods), the flags it passes to
    ``%%kilojoule``, and the kilojoule modules it imports"""
    found = set()
    for source in cells:
        stripped = source.lstrip()
        for line in source.split("\n"):
            m = re.match(r"\s*(?:from|import)\s+(kilojoule[\w.]*)", line)
            if m:
                found.add(f"import:{m.group(1)}")
        if not is_kilojoule_cell(stripped):
            continue
        first, _, body = stripped.partition("\n")
        found.update(f"flag:{f}" for f in first.split()[1:] if f.startswith("-"))
        try:
            tree = _parse(body)
        except SyntaxError:
            continue
        for stmt in tree.body:
            found.add(f"stmt:{type(stmt).__name__}")
            if isinstance(stmt, ast.Assign) and len(stmt.targets) > 1:
                found.add("stmt:multi-target")
            for node in ast.walk(stmt):
                found.add(f"node:{type(node).__name__}")
                if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp)):
                    found.add(f"op:{type(node.op).__name__}")
                elif isinstance(node, ast.Compare):
                    found.update(f"op:{type(o).__name__}" for o in node.ops)
                elif isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                    if name:
                        found.add(f"call:{name}")
                elif isinstance(node, ast.Subscript):
                    found.add(f"index:{type(node.slice).__name__}")
    return found


def select_core(entries, budget_seconds):
    """Choose the notebooks the routine test run replays: greedily, the
    one adding the most not-yet-covered features per second, until the
    replay time adds up to `budget_seconds`

    :param entries: dicts with ``name``, ``cells`` (sources) and ``seconds``
    :returns: set of chosen names
    """
    features = {e["name"]: _features(e["cells"]) for e in entries}
    cost = {e["name"]: e["seconds"] + 2.0 for e in entries}  # + process start
    covered, chosen, spent = set(), set(), 0.0
    while True:
        best, best_score = None, 0.0
        for name in features:
            if name in chosen or spent + cost[name] > budget_seconds:
                continue
            score = len(features[name] - covered) / cost[name]
            if score > best_score:
                best, best_score = name, score
        if best is None:
            break
        chosen.add(best)
        covered |= features[best]
        spent += cost[best]
    # leftover budget: the most statements per second
    by_value = sorted(
        (e for e in entries if e["name"] not in chosen),
        key=lambda e: -count_statements(e["cells"]) / cost[e["name"]],
    )
    for e in by_value:
        if spent + cost[e["name"]] <= budget_seconds:
            chosen.add(e["name"])
            spent += cost[e["name"]]
    return chosen


def count_statements(cells):
    """Number of assignment statements in the ``%%kilojoule`` cells"""
    n = 0
    for source in cells:
        if not is_kilojoule_cell(source):
            continue
        body = source.lstrip().split("\n", 1)[1] if "\n" in source.lstrip() else ""
        try:
            tree = _parse(body)
        except SyntaxError:
            continue
        n += sum(isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) for node in tree.body)
    return n


# ------------------------------------------------------------ replay worker


def _normalize(text, tmp):
    """Remove what legitimately changes between runs: memory addresses, the
    temporary working folder, and kiloJoule's own version (``kj.Sources()``
    cites it, and a development version changes with every commit)"""
    text = re.sub(r"0x[0-9A-Fa-f]{6,}", "0x?", text)
    for version in _running_versions():
        text = text.replace(version, "<kilojoule version>")
    for form in {tmp, tmp.replace("\\", "/"), tmp.replace("\\", "\\\\")}:
        text = text.replace(form, "<tmp>")
    return text


@functools.cache
def _running_versions():
    """The running kiloJoule's version and the one its CITATION.cff gives
    (``kj.Sources()`` cites both), the longer first"""
    found = set()
    try:
        import kilojoule

        version = getattr(kilojoule, "__version__", None)
        if version and version != "unknown":
            found.add(version)
    except Exception:
        pass
    try:
        cff = (REPO / "CITATION.cff").read_text(encoding="utf8")
        match = re.search(r'^version:\s*"?([^"\s]+)', cff, re.MULTILINE)
        if match:
            found.add(match.group(1))
    except OSError:
        pass
    return sorted(found, key=len, reverse=True)


class _ImageStub:
    """Stand-in for ``IPython.display.Image``: notebooks show problem
    figures by relative path, which the replay doesn't have"""

    def __init__(self, data=None, *args, filename=None, url=None, **kwargs):
        self.name = Path(str(filename or url or data or "")).name

    def _repr_markdown_(self):
        return f"[image {self.name}]"


def _stub(name):
    def stub(*args, **kwargs):
        return None

    stub.__name__ = name
    stub.__qualname__ = f"golden_stub.{name}"
    return stub


STUBBED = ("export_html", "export_pdf", "export_rubric", "name_and_date")


def _install_stubs():
    import IPython.display
    import IPython.core.display

    IPython.display.Image = _ImageStub
    IPython.core.display.Image = _ImageStub
    import kilojoule  # noqa: F401  (binds its names from the modules below)
    import kilojoule.export
    import kilojoule.solution_hash
    import kilojoule.rubric

    # which lines have an equation number is a matter of style (display.equation_numbers), tested by itself:
    # the recordings have the equations alone
    from kilojoule._showcalc import labels

    labels.numbered = lambda markdown: markdown

    stubs = {name: _stub(name) for name in STUBBED}
    originals = {}
    for module in (kilojoule.export, kilojoule.solution_hash, kilojoule.rubric):
        for name in STUBBED:
            if hasattr(module, name):
                originals.setdefault(id(getattr(module, name)), stubs[name])
    for modname, module in list(sys.modules.items()):
        if not (modname == "kilojoule" or modname.startswith("kilojoule.")):
            continue
        for name in list(vars(module)):
            value = vars(module)[name]
            if name == "Image" and value is not _ImageStub:
                setattr(module, name, _ImageStub)
            elif id(value) in originals and callable(value):
                setattr(module, name, originals[id(value)])


def _guard_writes(protected):
    """Refuse to write, move or delete anything inside the `protected` folders"""
    protected = [Path(p).resolve() for p in protected]

    def check(path):
        try:
            target = Path(os.fsdecode(path)).resolve()
        except (TypeError, ValueError, OSError):
            return
        for root in protected:
            if target == root or root in target.parents:
                raise PermissionError(f"golden replay: writing to {target} is blocked")

    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
            check(file)
        return real_open(file, mode, *args, **kwargs)

    builtins.open = guarded_open
    io.open = guarded_open
    for name in ("remove", "unlink", "rmdir", "mkdir", "makedirs"):
        real = getattr(os, name)

        def guarded(path, *args, _real=real, **kwargs):
            check(path)
            return _real(path, *args, **kwargs)

        setattr(os, name, guarded)
    for name in ("rename", "replace"):
        real = getattr(os, name)

        def guarded2(src, dst, *args, _real=real, **kwargs):
            check(src)
            check(dst)
            return _real(src, dst, *args, **kwargs)

        setattr(os, name, guarded2)


class _Recorder:
    """Collects what a cell displays, from ``display()`` and from the value
    of the cell's last expression"""

    def __init__(self, tmp):
        self.tmp = tmp
        self.outputs = []

    def publish(self, data, metadata=None, *args, **kwargs):
        self._add("display", data, metadata)

    def write_format_data(self, format_dict, md_dict=None):
        self._add("result", format_dict, md_dict)

    def _add(self, kind, data, metadata):
        record = {}
        for mime in RECORDED_MIMES:
            if mime in data:
                record[mime] = _normalize(str(data[mime]), self.tmp)
        if not record:
            if any(m.startswith("image/") for m in data) or "text/plain" not in data:
                return
            record["text/plain"] = _normalize(str(data["text/plain"]), self.tmp)
        kj = (metadata or {}).get("kilojoule") if isinstance(metadata, dict) else None
        if kj:
            record["metadata"] = json.loads(_normalize(json.dumps(kj, sort_keys=True), self.tmp))
        self.outputs.append({"kind": kind, **record})


def _close_figures():
    """Close every pyplot figure, as Jupyter's inline backend does after each
    cell (without importing matplotlib if the notebook hasn't)"""
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


def run_worker(cells_path, out_path, protected):
    """Replay one notebook's cells (runs in its own process; see
    :func:`replay`) and write the per-cell records to `out_path`"""
    job = json.loads(Path(cells_path).read_text(encoding="utf-8"))
    cells, settings = (job, []) if isinstance(job, list) else (job["cells"], job.get("settings", []))
    tmp = tempfile.mkdtemp(prefix="kj-golden-")
    # the notebook's settings files, each a folder further down, the
    # nearest in the folder the cells run in
    work = Path(tmp)
    for text in reversed(settings):
        work = work / "nb"
        work.mkdir()
        (work / SETTINGS_FILE).write_text(text, encoding="utf-8")
    os.chdir(work)
    os.mkdir("student")  # solution notebooks may copy diagrams and solution hashes here
    _guard_writes(protected)

    from traitlets.config import Config
    from IPython.core.interactiveshell import InteractiveShell

    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell.instance(config=config)
    recorder = _Recorder(tmp)
    shell.display_pub.publish = recorder.publish
    shell.displayhook.write_format_data = recorder.write_format_data
    _install_stubs()
    import kilojoule.magics

    shell.register_magics(kilojoule.magics.KilojouleMagics)

    records = []
    for source in cells:
        recorder.outputs = []
        sink = io.StringIO()
        start = time.perf_counter()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            result = shell.run_cell(source, store_history=True)
            _close_figures()
        error = result.error_before_exec or result.error_in_exec
        records.append(
            {
                "outputs": recorder.outputs,
                "error": (
                    {"type": type(error).__name__, "message": _normalize(str(error), tmp)[:2000]}
                    if error is not None
                    else None
                ),
                "seconds": round(time.perf_counter() - start, 3),
            }
        )
    Path(out_path).write_text(json.dumps(records), encoding="utf-8")


# ------------------------------------------------------------------ replay


def replay(cells, protected, timeout=600, settings=()):
    """Replay `cells` in a fresh Python process, with the notebook's
    `settings` files (:func:`settings_files`) and none of the user's own

    :returns: list of per-cell records (``outputs``, ``error``,
        ``seconds``), or a dict ``{"failed": message}`` if the process
        didn't finish
    """
    with tempfile.TemporaryDirectory(prefix="kj-golden-run-") as work:
        cells_path = Path(work) / "cells.json"
        out_path = Path(work) / "records.json"
        cells_path.write_text(json.dumps({"cells": cells, "settings": list(settings)}), encoding="utf-8")
        env = dict(os.environ)
        env.update(
            MPLBACKEND="Agg",
            PYTHONHASHSEED="0",
            PYTHONIOENCODING="utf-8",
            IPYTHONDIR=str(Path(work) / "ipython"),
            # this checkout's kilojoule, not the one that's installed: in a worktree they differ
            PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
            # an empty folder: the user's own kilojoule.toml isn't read
            KILOJOULE_CONFIG_DIR=str(Path(work) / "config"),
        )
        cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_worker",
               str(cells_path), str(out_path), *[str(p) for p in protected]]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"failed": f"timed out after {timeout} s"}
        if not out_path.exists():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-15:]
            return {"failed": f"exit code {proc.returncode}\n" + "\n".join(tail)}
        return json.loads(out_path.read_text(encoding="utf-8"))


def replay_many(jobs_by_key, protected, jobs=None, timeout=600, progress=None, settings=None):
    """Replay several cell lists in parallel

    :param jobs_by_key: key -> list of cell sources
    :param settings: key -> that notebook's settings files (none if missing)
    :returns: key -> what :func:`replay` returned
    """
    jobs = jobs or max(1, (os.cpu_count() or 2) - 2)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(replay, cells, protected, timeout, (settings or {}).get(key, ())): key
                   for key, cells in jobs_by_key.items()}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            key = futures[future]
            results[key] = future.result()
            if progress:
                progress(done, len(futures), key)
    return results


# ------------------------------------------------------------------ corpus


def _strip_timing(records):
    return [{"outputs": r["outputs"], "error": r["error"]} for r in records]


def merge_runs(first, second):
    """Combine two replays of the same cells: an output that differs
    between them is kept as ``{"unstable": true}`` and not compared"""
    merged = []
    for a, b in zip(first, second):
        outputs = []
        if len(a["outputs"]) == len(b["outputs"]):
            for oa, ob in zip(a["outputs"], b["outputs"]):
                outputs.append(oa if oa == ob else {"kind": oa["kind"], "unstable": True})
        else:
            outputs = [{"kind": "any", "unstable": True}]
        error = a["error"] if a["error"] == b["error"] else {"unstable": True}
        merged.append({"outputs": outputs, "error": error})
    return merged


def cell_errors(cells, records):
    """Indexes of ``%%kilojoule`` cells that raised"""
    return [i for i, (src, rec) in enumerate(zip(cells, records))
            if is_kilojoule_cell(src) and rec["error"]]


def load_corpus(corpus=None):
    """The corpus entries, sorted by name

    :returns: list of dicts (each with ``name``, ``source``, ``cells``, ...)
    """
    folder = Path(corpus or corpus_dir()) / NOTEBOOKS_DIR
    if not folder.is_dir():
        return []
    entries = []
    for path in sorted(folder.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["name"] = path.stem
        entries.append(entry)
    return entries


def protected_roots(entries):
    """Folders a replay must not write into: where the notebooks came from"""
    roots = {e["source_root"] for e in entries if e.get("source_root")}
    return sorted(roots) or [str(REPO.parent)]


def write_entry(corpus, name, entry):
    folder = Path(corpus) / NOTEBOOKS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    entry = {k: v for k, v in entry.items() if k != "name"}
    (folder / f"{name}.json").write_text(
        json.dumps(entry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _kilojoule_version():
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--tags"], cwd=REPO,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- compare


def _cell_label(source):
    lines = [l for l in source.split("\n") if l.strip()]
    head = lines[0] if lines else ""
    if head.startswith("%%") and len(lines) > 1:
        head += " / " + lines[1].strip()
    return head[:90]


def compare(entry, records):
    """Differences between a corpus entry and a new replay of it

    :returns: list of (cell index, description) pairs; empty if they match
    """
    if isinstance(records, dict):
        return [(None, "replay failed: " + records["failed"])]
    diffs = []
    for i, (cell, rec) in enumerate(zip(entry["cells"], records)):
        expected_outputs = cell["outputs"]
        got_outputs = rec["outputs"]
        problems = []
        if not (isinstance(cell["error"], dict) and cell["error"].get("unstable")):
            if cell["error"] != rec["error"]:
                problems.append(f"error: expected {cell['error']}, got {rec['error']}")
        if any(o.get("kind") == "any" for o in expected_outputs):
            pass
        elif len(expected_outputs) != len(got_outputs):
            problems.append(
                f"{len(got_outputs)} outputs instead of {len(expected_outputs)}\n"
                + _diff_text(_outputs_text(expected_outputs), _outputs_text(got_outputs))
            )
        else:
            for k, (exp, got) in enumerate(zip(expected_outputs, got_outputs)):
                if exp.get("unstable"):
                    continue
                if exp != got:
                    problems.append(f"output {k + 1}:\n" + _diff_text(_output_text(exp), _output_text(got)))
        if problems:
            diffs.append((i, "\n".join(problems)))
    if len(records) != len(entry["cells"]):
        diffs.append((None, f"{len(records)} cells replayed instead of {len(entry['cells'])}"))
    return diffs


def _output_text(output):
    parts = []
    for key in (*RECORDED_MIMES, "text/plain", "metadata"):
        if key in output:
            value = output[key] if isinstance(output[key], str) else json.dumps(output[key], indent=1, sort_keys=True)
            parts.append(f"[{key}]\n{value}")
    return "\n".join(parts)


def _outputs_text(outputs):
    return "\n".join(_output_text(o) for o in outputs)


def _changed_region(a, b, context=40, limit=240):
    """The part of two long lines that differs, with `context` characters
    on each side, so a one-symbol change in a long equation stays readable"""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1

    def clip(s):
        lo, hi = max(0, start - context), len(s) - max(0, end - context)
        text = s[lo:hi]
        if len(text) > limit:
            text = text[: limit // 2] + " … " + text[-limit // 2 :]
        return ("…" if lo > 0 else "") + text + ("…" if hi < len(s) else "")

    return clip(a), clip(b)


def _diff_text(expected, got, max_lines=40, long_line=160):
    a, b = expected.splitlines(), got.splitlines()
    lines = ["--- recorded", "+++ now"]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        lines.append(f"@@ line {i1 + 1} @@")
        if tag == "replace" and i2 - i1 == j2 - j1:
            for old, new in zip(a[i1:i2], b[j1:j2]):
                if max(len(old), len(new)) > long_line:
                    old, new = _changed_region(old, new)
                lines += [f"-{old}", f"+{new}"]
        else:
            lines += [f"-{l}" for l in a[i1:i2]] + [f"+{l}" for l in b[j1:j2]]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines)"]
    return "\n".join(lines)


def format_diffs(entry, diffs, max_cells=5):
    """A readable report of :func:`compare`'s differences for one notebook"""
    out = [f"{entry['name']}  ({entry.get('source', '?')})"]
    for i, text in diffs[:max_cells]:
        if i is None:
            out.append(text)
        else:
            out.append(f"--- cell {i + 1}: {_cell_label(entry['cells'][i]['source'])}")
            out.append(text)
    if len(diffs) > max_cells:
        out.append(f"... and {len(diffs) - max_cells} more cells differ")
    return "\n".join(out)


def replay_corpus(entries, jobs=None, progress=None):
    """Replay every corpus entry once

    :returns: entry name -> records (or ``{"failed": ...}``)
    """
    return replay_many({e["name"]: [c["source"] for c in e["cells"]] for e in entries},
                       protected_roots(entries), jobs=jobs, progress=progress,
                       settings={e["name"]: e.get("settings", []) for e in entries})


# --------------------------------------------------------------- commands


def _progress(done, total, key):
    print(f"\r  {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)


def cmd_record(args):
    corpus = Path(args.corpus or corpus_dir())
    candidates = find_notebooks(args.sources, root=args.root)
    print(f"{len(candidates)} notebooks with %%kilojoule under {', '.join(args.sources)}")
    snapshots = {}
    for path, root in candidates:
        try:
            cells = snapshot_cells(path)
        except (OSError, ValueError) as e:
            print(f"  skipped {path}: {e}")
            continue
        snapshots[entry_name(path, root)] = (path, root, cells, settings_files(path))
    protected = sorted({str(root) for _, root, _, _ in snapshots.values()})
    keys = {key: cells for key, (_, _, cells, _) in snapshots.items()}
    settings = {key: found for key, (_, _, _, found) in snapshots.items()}
    print("Replaying each notebook twice ...")
    first = replay_many(keys, protected, jobs=args.jobs, timeout=args.timeout, progress=_progress,
                        settings=settings)
    second = replay_many(keys, protected, jobs=args.jobs, timeout=args.timeout, progress=_progress,
                         settings=settings)

    survey = []
    for key, (path, root, cells, found) in sorted(snapshots.items()):
        a, b = first[key], second[key]
        row = {"name": key, "source": str(path), "statements": count_statements(cells)}
        if isinstance(a, dict) or isinstance(b, dict):
            row["status"] = "failed: " + (a if isinstance(a, dict) else b)["failed"].splitlines()[0]
        else:
            row["seconds"] = round(sum(r["seconds"] for r in a), 2)
            errs = cell_errors(cells, a)
            merged = merge_runs(_strip_timing(a), _strip_timing(b))
            unstable = sum(o.get("unstable", False) for r in merged for o in r["outputs"])
            row["unstable"] = unstable
            if errs:
                first_err = a[errs[0]]["error"]
                row["status"] = f"%%kilojoule error in cell {errs[0] + 1}: {first_err['type']}: {first_err['message'][:80]}"
            elif row["statements"] < args.min_statements:
                row["status"] = "too few statements"
            elif row["seconds"] > args.max_seconds:
                row["status"] = "too slow"
            else:
                row["status"] = "ok"
                row["entry"] = {
                    "format": FORMAT_VERSION,
                    "source": Path(path).resolve().relative_to(Path(root).parent).as_posix(),
                    "source_root": str(root),
                    "recorded": datetime.date.today().isoformat(),
                    "kilojoule": _kilojoule_version(),
                    "python": sys.version.split()[0],
                    "seconds": row["seconds"],
                    **({"settings": found} if found else {}),
                    "cells": [{"source": src, **rec} for src, rec in zip(cells, merged)],
                }
        survey.append(row)

    ok = [r for r in survey if r["status"] == "ok"]
    for row in ok:
        write_entry(corpus, row["name"], row["entry"])
    # merged into the survey of earlier recordings
    survey_path = corpus / "survey.json"
    rows = {}
    if survey_path.exists():
        rows = {r["name"]: r for r in json.loads(survey_path.read_text(encoding="utf-8"))}
    rows.update({r["name"]: {k: v for k, v in r.items() if k != "entry"} for r in survey})
    corpus.mkdir(parents=True, exist_ok=True)
    survey_path.write_text(json.dumps([rows[k] for k in sorted(rows)], indent=1), encoding="utf-8")
    _write_readme(corpus)
    print(f"{len(ok)} of {len(survey)} notebooks replay cleanly; wrote them to {corpus}")
    print(f"Survey of every candidate: {corpus / 'survey.json'}")
    cmd_select(argparse.Namespace(corpus=str(corpus), core_seconds=args.core_seconds))


def cmd_select(args):
    """Mark the core notebooks: the ones the routine test run replays"""
    corpus = Path(args.corpus or corpus_dir())
    entries = load_corpus(corpus)
    survey_path = corpus / "survey.json"
    survey = {}
    if survey_path.exists():
        survey = {r["name"]: r.get("seconds") for r in json.loads(survey_path.read_text(encoding="utf-8"))}
    for e in entries:
        if e.get("seconds") is None:
            e["seconds"] = survey.get(e["name"]) or 10.0
    core = select_core(
        [{"name": e["name"], "seconds": e["seconds"], "cells": [c["source"] for c in e["cells"]]}
         for e in entries],
        args.core_seconds,
    )
    for e in entries:
        e["core"] = e["name"] in core
        write_entry(corpus, e["name"], e)
    cmd_stats(argparse.Namespace(corpus=str(corpus)))


def _write_readme(corpus):
    (Path(corpus) / "README.md").write_text(
        "# kilojoule golden outputs\n\n"
        "Recorded displays of course notebooks, for kilojoule's golden-output tests "
        "(`tests/test_golden_outputs.py`, `tools/golden_outputs.py` in the kilojoule repo). "
        "Each file in `notebooks/` holds a snapshot of one notebook's code cells and what "
        "each cell displayed.\n\n"
        "Kept out of the repository: the notebooks contain worked course solutions.\n",
        encoding="utf-8",
    )


def _named_entries(args):
    """The corpus entries named on the command line (all if none are);
    exits with an error for a name that isn't in the corpus"""
    entries = load_corpus(args.corpus)
    if not args.names:
        return entries
    known = {e["name"] for e in entries}
    unknown = [n for n in args.names if n not in known]
    if unknown:
        sys.exit("not in the corpus: " + ", ".join(unknown))
    return [e for e in entries if e["name"] in args.names]


def cmd_check(args):
    entries = _named_entries(args)
    if args.core:
        entries = [e for e in entries if e.get("core")]
    if not entries:
        print(f"No corpus entries in {args.corpus or corpus_dir()}")
        return 1
    results = replay_corpus(entries, jobs=args.jobs, progress=_progress)
    failed = 0
    for entry in entries:
        diffs = compare(entry, results[entry["name"]])
        if diffs:
            failed += 1
            print(format_diffs(entry, diffs) + "\n")
    print(f"{len(entries) - failed} of {len(entries)} notebooks match")
    return 1 if failed else 0


def cmd_update(args):
    entries = _named_entries(args)
    corpus = Path(args.corpus or corpus_dir())
    jobs = {e["name"]: [c["source"] for c in e["cells"]] for e in entries}
    protected = protected_roots(entries)
    settings = {e["name"]: e.get("settings", []) for e in entries}
    first = replay_many(jobs, protected, jobs=args.jobs, progress=_progress, settings=settings)
    second = replay_many(jobs, protected, jobs=args.jobs, progress=_progress, settings=settings)
    changed = 0
    for entry in entries:
        a, b = first[entry["name"]], second[entry["name"]]
        if isinstance(a, dict) or isinstance(b, dict):
            print(f"{entry['name']}: replay failed, not updated")
            continue
        merged = merge_runs(_strip_timing(a), _strip_timing(b))
        new_cells = [{"source": c["source"], **rec} for c, rec in zip(entry["cells"], merged)]
        if new_cells != entry["cells"]:
            changed += 1
            entry.update(cells=new_cells, recorded=datetime.date.today().isoformat(),
                         kilojoule=_kilojoule_version(), python=sys.version.split()[0])
            write_entry(corpus, entry["name"], entry)
            print(f"updated {entry['name']}")
    print(f"{changed} of {len(entries)} notebooks updated")


def cmd_stats(args):
    everything = load_corpus(args.corpus)
    for label, entries in (("all", everything), ("core", [e for e in everything if e.get("core")])):
        cells = sum(len(e["cells"]) for e in entries)
        magic_cells = sum(is_kilojoule_cell(c["source"]) for e in entries for c in e["cells"])
        statements = sum(count_statements([c["source"] for c in e["cells"]]) for e in entries)
        outputs = sum(len(c["outputs"]) for e in entries for c in e["cells"])
        seconds = sum(e.get("seconds") or 0 for e in entries)
        features = set().union(*(_features([c["source"] for c in e["cells"]]) for e in entries)) if entries else set()
        print(f"{label:>4}: {len(entries)} notebooks, {cells} code cells, {magic_cells} %%kilojoule cells, "
              f"{statements} %%kilojoule statements, {outputs} recorded outputs, "
              f"{len(features)} features, {seconds:.0f} s of cell time")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_worker":
        run_worker(argv[1], argv[2], argv[3:])
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", help=f"corpus folder (default: ${CORPUS_ENV} or {DEFAULT_CORPUS})")
    parser.add_argument("--jobs", type=int, help="notebooks replayed at once")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="record notebooks into the corpus")
    rec.add_argument("--from", dest="sources", nargs="+", required=True,
                     help="notebooks, or folders to search")
    rec.add_argument("--root", help="folder entries are named from, to record single notebooks "
                     "under the same names as when recording a whole folder")
    rec.add_argument("--core-seconds", type=float, default=500.0,
                     help="replay time (summed over notebooks) of the core set")
    rec.add_argument("--min-statements", type=int, default=3)
    rec.add_argument("--max-seconds", type=float, default=30.0)
    rec.add_argument("--timeout", type=int, default=600)
    chk = sub.add_parser("check", help="replay the corpus and report differences")
    chk.add_argument("names", nargs="*")
    chk.add_argument("--core", action="store_true", help="only the core notebooks")
    sel = sub.add_parser("select", help="choose the core notebooks again")
    sel.add_argument("--core-seconds", type=float, default=500.0)
    upd = sub.add_parser("update", help="re-record outputs after a change that was meant")
    upd.add_argument("names", nargs="*")
    sub.add_parser("stats", help="count what the corpus holds")
    args = parser.parse_args(argv)
    return {"record": cmd_record, "check": cmd_check, "update": cmd_update,
            "select": cmd_select, "stats": cmd_stats}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
