"""Run a student version from the top, as a student would, to check that
the cells it keeps work without the ones it removed"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class RunError:
    """An error a cell raised

    :ivar cell: the cell's index in the student version
    :ivar name: the exception's name (``NameError``)
    :ivar value: its message
    :ivar first_line: the cell's first line
    """

    cell: int
    name: str
    value: str
    first_line: str

    @property
    def why_expected(self) -> str:
        """Why the error is expected (``""`` if it isn't): ``name_and_date()``
        refusing the ``Name = 'Jane Doe'`` placeholder, ``check_copy()``
        refusing ``Copy = 0``, or an export cell
        that can't find its notebook in a run without an editor"""
        if self.name == "ValueError" and "Update the Name variable" in self.value:
            return "the Name placeholder"
        if self.name == "ValueError" and "Type your exam's copy number" in self.value:
            return "the Copy placeholder"
        if self.name == "RuntimeError" and "Could not determine the current notebook's filename" in self.value:
            return "an export cell, run without an editor"
        return ""

    @property
    def expected(self) -> bool:
        """Whether students are meant to see it, or would only in this run
        (see :attr:`why_expected`)"""
        return bool(self.why_expected)

    def __str__(self) -> str:
        note = f" (expected: {self.why_expected})" if self.expected else ""
        return f"cell {self.cell} ({self.first_line}): {self.name}: {self.value}{note}"


def run_notebook(path: str | Path, kernel_name: Optional[str] = None, timeout: int = 600) -> List[RunError]:
    """Run a notebook from the top in a fresh kernel, in a copy of its
    folder so nothing it writes lands beside it, going on past errors

    Needs ``nbclient`` (which nbconvert brings) and the notebook's kernel.

    :param path: the notebook
    :param kernel_name: the kernel to use (default: the notebook's)
    :param timeout: seconds a cell may take
    :returns: a :class:`RunError` for each cell that raised one
    """
    import warnings

    import nbformat
    from nbclient import NotebookClient

    # zmq on Windows: "Proactor event loop does not implement add_reader"
    warnings.filterwarnings("ignore", message="Proactor event loop", category=RuntimeWarning)

    path = Path(path).resolve()
    nb = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="kj-student-run-") as tmp:
        folder = Path(tmp) / path.parent.name
        shutil.copytree(path.parent, folder, ignore=shutil.ignore_patterns("*.ipynb", ".ipynb_checkpoints"))
        options = {"timeout": timeout, "allow_errors": True, "resources": {"metadata": {"path": str(folder)}}}
        if kernel_name:
            options["kernel_name"] = kernel_name
        NotebookClient(nb, **options).execute()
    errors = []
    for index, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                first = next((ln.strip() for ln in cell.source.split("\n") if ln.strip()), "")
                errors.append(RunError(index, out.get("ename", ""), out.get("evalue", ""), first[:60]))
    return errors
