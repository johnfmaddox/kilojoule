"""Build step pyproject.toml can't express: ship CITATION.cff, which GitHub
and Zenodo need at the repository's root, inside the package, where
``kj.Sources()`` reads it (kilojoule/references/_citation.py). Everything else about
the build is in pyproject.toml."""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

CITATION = Path(__file__).resolve().parent / "CITATION.cff"


class BuildPy(build_py):
    """build_py, plus a copy of CITATION.cff in the built package"""

    def run(self):
        super().run()
        if not self.dry_run and CITATION.is_file():
            target = Path(self.build_lib, "kilojoule", "CITATION.cff")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CITATION, target)


setup(cmdclass={"build_py": BuildPy})
