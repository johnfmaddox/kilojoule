"""Build steps pyproject.toml can't express. Everything else about the build
is in pyproject.toml.

- CITATION.cff, which GitHub and Zenodo need at the repository's root, is
  shipped inside the package, where ``kj.Sources()`` reads it
  (kilojoule/references/_citation.py).
- The JupyterLab extension (jupyterlab/) is given kiloJoule's own version:
  in its package.json, which ``jupyter labextension list`` shows, and in
  remoteEntry.js, which asks for the extension's other files by it, so a
  browser doesn't keep an older release's. In the repository both say
  0.0.0, for a checkout.
"""

import json
import re
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

from distutils.command.install_data import install_data  # isort: skip  (setuptools's own distutils, once it's imported)

CITATION = Path(__file__).resolve().parent / "CITATION.cff"


class BuildPy(build_py):
    """build_py, plus a copy of CITATION.cff in the built package"""

    def run(self):
        super().run()
        if not self.dry_run and CITATION.is_file():
            target = Path(self.build_lib, "kilojoule", "CITATION.cff")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CITATION, target)


def lab_version(version):
    """A version of kiloJoule's as a JavaScript package writes it: 0.7.0 as it is, 0.7.0rc1 as
    0.7.0-rc.1, 0.6.1.dev350 as 0.6.1-dev.350"""
    found = re.fullmatch(r"(\d+(?:\.\d+){0,2})(?:\.?(a|b|rc|dev|post)\.?(\d+))?(?:\+.*)?", version)
    if not found:
        return version
    numbers = (found.group(1).split(".") + ["0", "0"])[:3]
    return ".".join(numbers) + (f"-{found.group(2)}.{found.group(3)}" if found.group(2) else "")


class InstallData(install_data):
    """install_data, with kiloJoule's version written in the JupyterLab extension's files as they're laid out"""

    def run(self):
        super().run()
        version = lab_version(self.distribution.get_version())
        for name in self.get_outputs():
            file = Path(name)
            if file.parts[-3:-1] == ("labextensions", "kilojoule") and file.name == "package.json":
                package = json.loads(file.read_text(encoding="utf-8"))
                package["version"] = version
                file.write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
            elif file.parts[-4:-1] == ("labextensions", "kilojoule", "static") and file.name == "remoteEntry.js":
                text = file.read_text(encoding="utf-8")
                made, count = re.subn(r'^(  const VERSION = )"[^"]*";$', rf'\1"{version}";', text, flags=re.M)
                if count != 1:
                    raise RuntimeError("remoteEntry.js has no line that sets VERSION")
                file.write_text(made, encoding="utf-8", newline="\n")


setup(cmdclass={"build_py": BuildPy, "install_data": InstallData})
