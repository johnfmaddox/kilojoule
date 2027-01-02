"""Calculations don't need the tools for teaching. The packages that make, publish and grade coursework
use the calculations, not the other way around, so a notebook never loads them, and they could be
installed separately some day. Something both need belongs outside them, as the markers' grammar
(kilojoule/_markers.py) does."""

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "kilojoule"
#: the packages that make, publish and grade coursework
TEACHING = {"assignments", "course", "grading", "problems", "questions", "rubric"}
#: what works on whole notebooks and course folders, for students and instructors, and so uses those
TOOLS = {"editor", "export", "homework", "migrate", "settings", "walkthrough"}


def _imports(path):
    """``(line, module)`` for every import in a file, those inside functions too: ``from ..rubric import x``
    in ``kilojoule/display/_latex.py`` gives ``kilojoule.rubric`` and ``kilojoule.rubric.x``"""
    package = path.relative_to(ROOT).parts[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = ".".join((*package[:len(package) - node.level + 1], *filter(None, [node.module]))) \
                if node.level else node.module
            yield node.lineno, base
            yield from ((node.lineno, f"{base}.{alias.name}") for alias in node.names)


def _of_teaching():
    """``{part of the package: ["file:line imports module", ...]}``, a part being a module or package
    right under ``kilojoule``"""
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        part = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
        if part in TEACHING:
            continue
        for line, module in _imports(path):
            names = module.split(".")
            if names[0] == "kilojoule" and len(names) > 1 and names[1] in TEACHING:
                found.setdefault(part, []).append(f"{path.relative_to(ROOT).as_posix()}:{line} imports {module}")
    return found


def test_only_the_tools_import_the_teaching_packages():
    found = _of_teaching()
    others = [each for part, uses in found.items() if part not in TOOLS for each in uses]
    assert not others, "move what both need out of the teaching package:\n" + "\n".join(others)
    assert set(found) == TOOLS  # one that no longer uses them comes off the list


def test_a_notebook_with_markers_loads_none_of_them():
    code = f"""
        import sys
        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("thermo", quiet=True)
        calc = kj.Calculations(globals(), '''
        #= W = F*d  #[box]
        F = Quantity(2, "N")
        d = Quantity(3, "m")
        W = (F*d).to("J")  #[3 find show=SNr] Work
        '''.replace("\\n        ", "\\n"))
        assert calc._finds[0]["value"]["base"] == 6
        from kilojoule.export import export_pdf
        print(sorted({{name.split(".")[1] for name in sys.modules if name.startswith("kilojoule.")}} & {TEACHING!r}))
        from kilojoule.export import export_rubric
        print(export_rubric.__module__)
        """
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore", PYTHONPATH=str(ROOT))
    ran = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env,
                         timeout=300)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split("\n")[-3:-1] == ["[]", "kilojoule.rubric"], ran.stdout
