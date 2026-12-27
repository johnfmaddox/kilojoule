"""Build a site where kiloJoule runs in the browser (JupyterLite), with a few notebooks to try

    python tools/build_lite.py [-o FOLDER]

The site is plain files, for GitHub Pages or any web server: Python runs
in the visitor's browser (Pyodide), so there's nothing to install and no
server to keep. This checkout's kiloJoule is built as a wheel and written
into the site's package list with what it needs, so a notebook imports it
with no ``%pip install`` cell. The wheel's JupyterLab extension goes in too:
the Formulas, Snippets and Figures views (docs/jupyterlab.md). Pyodide itself and its own packages (NumPy,
SciPy, CoolProp, ...) come from its CDN when a notebook starts.

Needs ``uv`` and the network. JupyterLite is installed by ``uv`` for the
build alone, in the versions pinned below. To look at the site:

    python -m http.server -d dist/lite

See docs/lite.md for what works in a browser and what can't.
"""

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "lite"

#: what builds the site. The kernel decides the Pyodide, so they change together
BUILD = ("jupyterlite-core==0.9.0", "jupyterlite-pyodide-kernel[lock]==0.9.0",
         "jupyter-server",  # lists the notebooks
         "ipywidgets>=8", "jupyterlab-widgets", "anywidget")  # the widgets bring their front ends
PYODIDE = "314.0.8"  # Python 3.14
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
#: beside kiloJoule and what it needs: kj.formulas.browse()
SPECS = ("ipywidgets>=8",)
PREFETCH = ("ipywidgets",)
#: packages whose Pyodide version another's metadata refuses, though Pyodide ships
#: the two together (sympy 1.14 asks for mpmath<1.4, beside mpmath 1.4.1)
OVERRIDES = ("mpmath",)

HEADER = "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup({preset!r})"

#: the notebooks: (file name, preset, parts). A part is Markdown, ("code", text),
#: or ("snippet", id) for one of kj.snippets with its example data
NOTEBOOKS = (
    ("1 Calculations with units.ipynb", "heat transfer", (
        "# Calculations with units\n\n"
        "This is [kiloJoule](https://github.com/johnfmaddox/kilojoule) running in your browser: nothing is "
        "installed, and nothing you type leaves this page. Run each cell with **Shift+Enter**. The first one "
        "takes a while, as Python itself is loaded.\n\n"
        "Your changes are kept in this browser only. Download a notebook to keep it.",
        ("header",),
        "A cell that starts with `%%kilojoule` shows each calculation as an equation, with the numbers put in. "
        "Every value has units, and they're checked and converted for you.",
        ("snippet", "given_and_find"),
        ("code", "%%kilojoule\n\"### Analysis\"\nQdot = (h_bar*A_s*(T_s - T_inf)).to('W')"),
        "Change a value or a unit above and run the cells again. Then try a mistake: add a temperature to an "
        "area and see what it says.",
        "## Plots\n\nQuantities go into Matplotlib as they are; `.to()` picks the units plotted.",
        ("snippet", "parametric_study"),
    )),
    ("2 Solving and optimizing.ipynb", "heat transfer", (
        "# Solving and optimizing\n\n"
        "With `--solve`, write the equations as they are and kiloJoule finds the unknowns.",
        ("header",),
        ("snippet", "solve_equations"),
        "## A differential equation",
        ("snippet", "solve_ode"),
        "## The best design\n\n`kj.Design` is a value for kiloJoule to choose.",
        ("snippet", "optimize_design"),
        "In a browser the solver has no time limit (`solver.time_limit`): a hard system of equations can keep "
        "a cell busy until you restart the kernel.",
    )),
    ("3 Formulas.ipynb", "heat transfer", (
        "# The formula library\n\n"
        "kiloJoule has several hundred formulas, each with its conditions and its source. Search them here, or "
        "with `kj.formulas.search(\"...\")`.",
        ("header",),
        ("code", "kj.formulas.browse()"),
        "A formula is called with units, and says which of its cases applies.",
        ("snippet", "formula_profile"),
        "More to start from, for plots, tables and fits:",
        ("code", "kj.snippets.search()"),
    )),
    ("4 Steam and refrigerants (slow).ipynb", "thermo", (
        "# Properties of real fluids\n\n"
        "> **This one is slow in a browser.** The first cell that looks up a property takes a minute or more, "
        "while CoolProp starts, and the diagram takes about as long. On your own computer both take a second "
        "or two.",
        ("header",),
        ("snippet", "fix_states"),
        ("code", "kj.states"),
        "## A cycle on a T-s diagram",
        ("snippet", "cycle_diagram"),
    )),
)


def notebooks():
    """``{file name: notebook}``, as the JSON to write"""
    from kilojoule import snippets

    def cell(kind, text):
        new = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
        return new | ({"execution_count": None, "outputs": []} if kind == "code" else {})

    books = {}
    for name, preset, parts in NOTEBOOKS:
        cells = []
        for part in parts:
            if isinstance(part, str):
                cells.append(cell("markdown", part))
            elif part[0] == "header":
                cells.append(cell("code", HEADER.format(preset=preset)))
            elif part[0] == "code":
                cells.append(cell("code", part[1]))
            else:
                snippet = snippets.get(part[1])
                if snippet.preset not in (preset, "heat transfer"):
                    raise ValueError(f"{name}: the snippet {part[1]} is for kj.setup({snippet.preset!r})")
                cells += [cell("code", snippets.text_of(c)) for c in snippet.cells({"kj"})]
        books[name] = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
            "kernelspec": {"display_name": "Python (Pyodide)", "language": "python", "name": "python"},
            "language_info": {"name": "python"}}}
    return books


def overrides(lock):
    """The lines that keep Pyodide's own versions of `OVERRIDES`, from its package list"""
    packages = lock["packages"]
    return [f"{name} @ {CDN}{packages[name]['file_name']}" for name in OVERRIDES if name in packages]


def config(output, overrides_file, wheel):
    """``jupyter_lite_config.json``: what ``jupyter lite build`` is told"""
    return {
        "LiteBuildConfig": {"contents": ["files"], "output_dir": str(output), "no_sourcemaps": True,
                            # kiloJoule's wheel has its JupyterLab extension: the formulas and snippets views
                            "federated_extensions": [str(wheel)]},
        "PyodideLockAddon": {
            "enabled": True,
            "pyodide_lock_url": CDN + "pyodide-lock.json",
            "wheels": ["wheels"],
            "specs": list(SPECS),
            # loaded as the kernel starts: a cell's own imports don't name them
            "prefetch_extra": list(PREFETCH),
            "pyodide_lock_uv_options": {"extra_uv_args": ["--overrides", str(overrides_file)]},
        },
    }


#: ``jupyter-lite.json``. exposeAppInBrowser: ``window.jupyterapp``, for a test to run the notebooks with
SITE = {"jupyter-lite-schema-version": 0,
        "jupyter-config-data": {"appName": "kiloJoule", "exposeAppInBrowser": True}}


def _run(*command, cwd):
    print("+", *command, flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _write(path, data):
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def build(output=ROOT / "dist" / "lite"):
    """Build the site in the folder `output`, replacing what's there, and return it"""
    output = Path(output).resolve()
    if not shutil.which("uv"):
        raise SystemExit("build_lite needs uv: https://docs.astral.sh/uv/")
    for folder in (WORK, output):
        shutil.rmtree(folder, ignore_errors=True)
    (WORK / "files").mkdir(parents=True)
    _run("uv", "build", "--wheel", "--out-dir", str(WORK / "wheels"), str(ROOT), cwd=ROOT)
    for name, notebook in notebooks().items():
        _write(WORK / "files" / name, notebook)
    with urllib.request.urlopen(CDN + "pyodide-lock.json") as response:
        lock = json.load(response)
    (WORK / "overrides.txt").write_text("\n".join(overrides(lock)) + "\n", encoding="utf-8")
    [wheel] = (WORK / "wheels").glob("kilojoule-*.whl")
    _write(WORK / "jupyter_lite_config.json", config(output, WORK / "overrides.txt", wheel))
    _write(WORK / "jupyter-lite.json", SITE)
    with_ = [part for requirement in BUILD for part in ("--with", requirement)]
    _run("uv", "run", "--no-project", "--python", "3.14", *with_, "jupyter", "lite", "build", cwd=WORK)
    packages = json.loads((output / "static" / "pyodide-lock" / "pyodide-lock.json").read_text("utf-8"))["packages"]
    if "kilojoule" not in packages:
        raise SystemExit("the site was built without kiloJoule in its package list: see the messages above")
    (output / ".nojekyll").write_text("", encoding="utf-8")  # GitHub Pages: serve every file as it is
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "dist" / "lite", help="the site's folder")
    output = build(parser.parse_args().output)
    size = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
    print(f"{output}: {size/1e6:.0f} MB. To look at it: {Path(sys.executable).name} -m http.server -d {output}")


if __name__ == "__main__":
    main()
