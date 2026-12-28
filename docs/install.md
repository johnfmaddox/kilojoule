---
title: Installing kiloJoule
updated: 2026-12-27
---

# Installing kiloJoule

kiloJoule is a Python package for Windows, macOS and Linux. It needs two things:

- **Python 3.14 or later.**
- **A program that opens Jupyter notebooks:** JupyterLab, Jupyter Notebook or VS Code.

If you have both already, one command installs it:

```bash
pip install kilojoule
```

If you don't, or you'd rather keep kiloJoule apart from your other Python work, [install it with uv](#with-uv), which brings its own Python.

> [!tip] Nothing to install
>
> To try kiloJoule first, [open it in your browser](https://johnfmaddox.github.io/kilojoule/lab/index.html?path=1%20Calculations%20with%20units.ipynb). Python runs in the page, so there's nothing to set up. [In a browser](lite.md) says what works there and what doesn't.

> [!note] In a course
>
> If you're taking a course that uses kiloJoule, follow the course's own setup guide. It installs kiloJoule along with the course's files, in the version the course was written with ([Course files](course-files.md)).

## With uv

[uv](https://docs.astral.sh/uv/) is a small program that installs Python and Python packages. It keeps what each folder uses inside that folder, so nothing you install here changes another project.

**1. Install uv.** In a terminal (on Windows, PowerShell):

| System | Command |
| --- | --- |
| Windows | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| macOS or Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

Close the terminal and open a new one, so it finds the new command. `uv --version` should print a version number. [uv's own guide](https://docs.astral.sh/uv/getting-started/installation/) has other ways to install it.

**2. Make a folder for your notebooks, with kiloJoule in it.**

```bash
mkdir kj-notebooks
cd kj-notebooks
uv init --bare --python 3.14
uv add kilojoule jupyterlab
```

The folder can have any name. The last two commands leave three things in it:

| In the folder | What it is |
| --- | --- |
| `pyproject.toml` | the list of what the folder uses: kiloJoule and JupyterLab |
| `.venv` | the folder's own Python 3.14, with the packages in it |
| `uv.lock` | the exact version of each package, so the folder can be set up the same way on another computer |

Your other Python work isn't touched: uv keeps what it downloads in a folder of its own, and deleting `kj-notebooks` removes the rest.

**3. Start JupyterLab.**

```bash
uv run jupyter lab
```

`uv run` runs a command with the folder's Python, so there's nothing to activate. Use it from this folder for every command on this page: `uv run kilojoule --version`.

## With pip

Use pip when you already have Python 3.14. A virtual environment keeps kiloJoule and what it needs apart from your other work.

On Windows:

```powershell
mkdir kj-notebooks
cd kj-notebooks
py -3.14 -m venv .venv
.venv\Scripts\activate
python -m pip install kilojoule jupyterlab
jupyter lab
```

On macOS or Linux:

```bash
mkdir kj-notebooks
cd kj-notebooks
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install kilojoule jupyterlab
jupyter lab
```

The line with `activate` is the one to repeat each time you open a new terminal. On Windows, if `py` isn't found, write `python` in its place, once `python --version` says 3.14 or later.

## With conda

kiloJoule is published on PyPI, so in a conda environment it's installed with pip:

```bash
conda create -n kilojoule python=3.14
conda activate kilojoule
python -m pip install kilojoule jupyterlab
jupyter lab
```

## The program you work in

The commands above install JupyterLab. All three programs open the same notebooks.

| Program | What to install | How to start it |
| --- | --- | --- |
| JupyterLab | `jupyterlab` | `jupyter lab` |
| Jupyter Notebook | `notebook` | `jupyter notebook` |
| VS Code | [VS Code](https://code.visualstudio.com) and its **Python** and **Jupyter** extensions, and `ipykernel` in the Python that has kiloJoule | open the folder, open a notebook, click **Select Kernel** and choose the folder's `.venv` |

- **`ipykernel` comes with JupyterLab and Jupyter Notebook.** If you install neither, add it yourself: `uv add ipykernel`, or `python -m pip install ipykernel`.
- **kiloJoule's views come with it in JupyterLab and Jupyter Notebook.** In JupyterLab, click **kJ** in the right side bar to search the formulas and insert code ([The JupyterLab extension](jupyterlab.md)). They need JupyterLab 4 or Jupyter Notebook 7.
- **VS Code has an extension of its own** ([The VS Code extension](editor.md)).

## Check that it works

In a terminal:

```bash
kilojoule --version
```

It prints `kilojoule` and the version, 0.7.0 or later. Then, in a new notebook, run:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo")
```

It answers with one line that starts `kiloJoule set up for thermo`. [Your first notebook](first-notebook.md) goes on from there.

## Optional parts

kiloJoule's calculations, properties, formulas, solver and plots need nothing more. A few features need another package or another program, and each says so when it's missing.

### Python packages

An *extra* is a name in brackets that installs a feature's packages along with kiloJoule: `python -m pip install "kilojoule[widgets]"`, or `uv add "kilojoule[widgets]"`.

| Extra | For | Installs |
| --- | --- | --- |
| `widgets` | `kj.formulas.browse()` and `kj.problems.browse()`, which search with buttons and lists in a notebook | ipywidgets |
| `grading` | grading packets, score sheets, and hand work in an exported PDF | pypdf, openpyxl |
| `scan` | sorting scanned worksheets by their QR codes | pypdf, zxing-cpp, pypdfium2 |
| `course` | publishing a course's files; students don't need it | PyYAML |
| `jupyter` | the memory a notebook is using, shown in Jupyter's status bar | jupyter-resource-usage |
| `test` | running kiloJoule's own tests | pytest and the packages above |
| `docs` | building these pages | Sphinx, Furo, MyST |

Two packages have no extra: `pypdfium2` puts hand work into an exported web page, and `pypandoc-binary` brings pandoc (below).

### Other programs

| For | You need |
| --- | --- |
| `export_pdf()`, and a homework's PDF ([Exporting a notebook](exporting.md)) | LaTeX and pandoc |
| printed worksheets and rubrics ([Student versions](assignments.md), [Grading rubrics](rubrics.md)) | LaTeX and pandoc |
| `kilojoule course update` ([Course files](course-files.md)) | git |

**LaTeX** is a large download, and nothing else needs it, so it can wait until you want a PDF.

| System | How |
| --- | --- |
| Windows | `winget install --id MiKTeX.MiKTeX -e`, or the installer from [miktex.org](https://miktex.org/download). Then, in a new terminal, `initexmf --set-config-value=[MPM]AutoInstall=yes` lets MiKTeX fetch the pieces it needs without asking |
| macOS | the installer from [tug.org/mactex](https://tug.org/mactex/) |
| Linux | your package manager, such as `sudo apt install texlive-xetex texlive-latex-extra texlive-fonts-recommended texlive-plain-generic` |

**pandoc** comes two ways:

- **As a Python package,** `pypandoc-binary` (`uv add pypandoc-binary`, or `python -m pip install pypandoc-binary`). This is enough for `export_pdf()` and a homework's PDF.
- **As a program,** from [pandoc.org](https://pandoc.org/installing.html). Worksheets and rubrics need this one.

`export_html()` needs neither LaTeX nor pandoc.

## Updating

| Installed with | To get the latest release |
| --- | --- |
| uv | `uv lock --upgrade-package kilojoule`, then `uv sync` |
| pip, in a virtual environment or conda's | `python -m pip install --upgrade kilojoule` |

Restart any notebook that's open, so it loads the new version. `kilojoule --version` in a terminal, or `kj.__version__` in a notebook, says which one you have.

- The [changelog](changelog.rst) lists what each release changed.
- Before 1.0, a release can change how a notebook is written. [Migrating notebooks](migrating.md) rewrites notebooks made for an older kiloJoule.

To try what the next release will have, install from the `devel` branch, which needs git:

```bash
python -m pip install "git+https://github.com/johnfmaddox/kilojoule@devel"
```

## When something goes wrong

| What you see | Why | What to do |
| --- | --- | --- |
| `No module named 'kilojoule.symbols'`, or the version is 0.6 | The Python is older than 3.14, so pip chose the last release that runs on it. That release is written differently from these pages. | Install with Python 3.14: `python --version` says which you have. [With uv](#with-uv) gets 3.14 for you. |
| `No module named 'kilojoule'` in a notebook | The notebook is running a Python that doesn't have kiloJoule. | Choose the kernel that has it (VS Code: **Select Kernel**, then the folder's `.venv`), or start Jupyter from the folder with `uv run jupyter lab`. `import sys; print(sys.executable)` in a cell shows which Python the notebook has. |
| `Cell magic %%kilojoule not found` | The notebook hasn't imported kiloJoule since its kernel started. | Run the notebook's first cell, the one with `import kilojoule as kj`. |
| `kilojoule` isn't recognized as a command | The terminal isn't using the Python that has kiloJoule. | `uv run kilojoule ...` in the folder, or `python -m kilojoule ...` ([If the command isn't found](command-line.md#if-the-command-isnt-found)). |
| `uv` isn't recognized as a command | The terminal was open before uv was installed. | Close it and open a new one. |
| On Windows, `activate` "cannot be loaded because running scripts is disabled" | PowerShell doesn't run scripts until you allow it. | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, once, then the `activate` line again. With uv there's nothing to activate. |
| No **kJ** in JupyterLab's right side bar | kiloJoule is in a different Python from the one that runs JupyterLab, or JupyterLab is older than 4. | Install both in one environment, then start JupyterLab again. |
| `export_pdf()` says it needs LaTeX or pandoc | Neither comes with kiloJoule. | [Other programs](#other-programs), above. |

Questions and bug reports are welcome on [GitHub](https://github.com/johnfmaddox/kilojoule/issues).

## From here

- [Your first notebook](first-notebook.md): one small problem, from an empty notebook to a finished one.
- [Setting up a notebook](setup.md): the three lines every notebook starts with.
- [The VS Code extension](editor.md) and [the JupyterLab extension](jupyterlab.md).
