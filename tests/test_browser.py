"""What kiloJoule needs to run in a browser's Python (Pyodide, JupyterLite),
checked without one, and the site tools/build_lite.py builds"""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent
#: packages with no build for a browser, or that need one (tornado, pyzmq)
NOT_IN_A_BROWSER = ("nbconvert", "ipynbname", "nbclient", "jupyter_client", "tornado", "zmq")

pytestmark = pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="needs the repository")


def _required(platform):
    """The packages ``pip install kilojoule`` asks for on `platform`"""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = map(Requirement, project["dependencies"])
    return {r.name for r in requirements if r.marker is None or r.marker.evaluate({"sys_platform": platform})}


def test_a_browser_is_not_asked_for_what_it_cannot_install():
    # nbconvert needs tornado and pyzmq, and ipynbname a Jupyter server
    assert not _required("emscripten") & {"nbconvert", "ipynbname"}
    assert {"nbconvert", "ipynbname"} <= _required("linux")
    assert _required("linux") - _required("emscripten") == {"nbconvert", "ipynbname"}


def test_a_notebook_starts_without_them():
    # the header's lines and a cell, where importing any of them fails
    code = "\n".join([
        "import sys",
        f"sys.modules.update(dict.fromkeys({NOT_IN_A_BROWSER!r}))",
        "import kilojoule as kj",
        "from kilojoule.symbols import *",
        "kj.setup('heat transfer', quiet=True)",
        "import kilojoule.export, kilojoule.display, kilojoule.formulas, kilojoule.snippets",
        "print(kj.solve('2*zeta_1 = 6')['zeta_1'])",
    ])
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().startswith("3")


# ---------------------------------------------------------------- the site (tools/build_lite.py)


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.delitem(sys.modules, "build_lite", raising=False)
    import build_lite

    return build_lite


def test_the_sites_notebooks_start_with_the_header_and_have_no_install_cell(tool):
    books = tool.notebooks()
    assert len(books) == len(tool.NOTEBOOKS) >= 3
    for name, book in books.items():
        assert name.endswith(".ipynb") and book["nbformat"] == 4
        assert book["metadata"]["kernelspec"]["name"] == "python"  # the browser's kernel, so nothing is asked
        code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        assert code[0].startswith("import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup(")
        assert not any("pip install" in c or "${" in c for c in code)
        assert all(c["outputs"] == [] and c["execution_count"] is None
                   for c in book["cells"] if c["cell_type"] == "code")


def test_the_sites_notebooks_are_code_that_compiles(tool):
    for name, book in tool.notebooks().items():
        for cell in book["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and not source.startswith("%%"):
                compile(source, name, "exec")


def test_a_snippet_for_another_setup_is_refused(tool, monkeypatch):
    monkeypatch.setattr(tool, "NOTEBOOKS", (("a.ipynb", "heat transfer", (("snippet", "cycle_diagram"),)),))
    with pytest.raises(ValueError, match="cycle_diagram is for kj.setup"):
        tool.notebooks()


def test_the_site_keeps_pyodides_own_versions(tool):
    lock = {"packages": {"mpmath": {"file_name": "mpmath-1.4.1-py3-none-any.whl"}, "numpy": {"file_name": "n.whl"}}}
    assert tool.overrides(lock) == [f"{tool.CDN}mpmath-1.4.1-py3-none-any.whl".join(["mpmath @ ", ""])]
    made = tool.config(Path("out"), Path("overrides.txt"), Path("wheels/kilojoule-1-py3-none-any.whl"))
    lock_settings = made["PyodideLockAddon"]
    assert lock_settings["enabled"] and lock_settings["wheels"] == ["wheels"]
    assert "ipywidgets" in lock_settings["prefetch_extra"]  # kj.formulas.browse()
    assert tool.PYODIDE in lock_settings["pyodide_lock_url"]
    assert made["LiteBuildConfig"]["contents"] == ["files"]
    assert made["LiteBuildConfig"]["federated_extensions"] == [str(Path("wheels/kilojoule-1-py3-none-any.whl"))]


def test_a_python_without_a_user_packages_folder(monkeypatch):
    # Pyodide's: `import kilojoule` failed there
    import site

    from kilojoule._uncertainty import _infer

    monkeypatch.setattr(site, "getusersitepackages", lambda: None)
    folders = _infer._installed()
    assert folders and all(isinstance(folder, str) for folder in folders)
