"""The JupyterLab extension (jupyterlab/): that the wheel carries every file
it loads, and that it and kilojoule.editor name the same things. What it
does in a browser is tried by tools/test_lite.py."""

import json
import re
import tomllib
from pathlib import Path

import pytest

from kilojoule import editor

ROOT = Path(__file__).resolve().parent.parent
FOLDER = "share/jupyter/labextensions/kilojoule"

pytestmark = pytest.mark.skipif(not (ROOT / "jupyterlab").is_dir(), reason="needs the repository's jupyterlab folder")


@pytest.fixture(scope="module")
def shipped():
    """Where the wheel puts each file: folder -> the repository's paths"""
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["data-files"]


@pytest.fixture(scope="module")
def script():
    return (ROOT / "jupyterlab" / "static" / "remoteEntry.js").read_text(encoding="utf-8")


def _constant(script, name):
    """A constant's value, written in the script as a JSON string or number"""
    return json.loads(re.search(rf"^  const {name} = (\"(?:[^\"\\]|\\.)*\"|\d+);$", script, re.MULTILINE).group(1))


def test_every_file_the_wheel_names_is_there(shipped):
    assert set(shipped) == {FOLDER, f"{FOLDER}/static"}
    for paths in shipped.values():
        for path in paths:
            assert (ROOT / path).is_file(), path


def test_jupyterlab_finds_the_extension_where_its_package_says(shipped, script):
    package = json.loads((ROOT / "jupyterlab" / "package.json").read_text(encoding="utf-8"))
    assert shipped[FOLDER] == ["jupyterlab/package.json"]
    static = {Path(path).name for path in shipped[f"{FOLDER}/static"]}
    build = package["jupyterlab"]["_build"]
    assert build["load"] == "static/remoteEntry.js" and "remoteEntry.js" in static
    assert build["extension"] == "./extension" and 'module !== "./extension"' in script
    assert FOLDER.endswith("/" + package["name"]) and _constant(script, "NAME") == package["name"]
    assert _constant(script, "VERSION") == package["version"]


def test_the_wheel_has_every_file_the_extension_loads(shipped, script):
    static = {Path(path).name for path in shipped[f"{FOLDER}/static"]}
    asked = set(re.findall(r'\b(?:script|text|beside)\("([^"]+)"\)', script))
    assert asked == {"skeleton.js", "page.js", "stops.js", "groups.js", "views.js", "page.css", "lab.css", "kj.svg", "footnotes.js"}
    # and each page's own script, named by its id in skeleton.js
    skeleton = (ROOT / "vscode" / "media" / "skeleton.js").read_text(encoding="utf-8")
    pages = set(re.findall(r'^      id: "(\w+)",$', skeleton, re.MULTILINE))
    assert pages == {"formulas", "snippets", "figures", "properties", "plots"} and "script(`${page.id}.js`)" in script
    assert asked | {f"{page}.js" for page in pages} | {"remoteEntry.js"} == static


def test_the_pages_are_the_vs_code_extensions_own(shipped):
    # one copy of each: what's fixed for one host is fixed for the other
    for path in shipped[f"{FOLDER}/static"]:
        assert path.startswith("vscode/media/") or Path(path).name in ("remoteEntry.js", "stops.js", "views.js", "lab.css")
    page = (ROOT / "vscode" / "media" / "page.js").read_text(encoding="utf-8")
    assert "window.kjHost ?? vscodeHost()" in page


def test_the_extension_and_the_kernel_name_the_same_comm(script):
    assert _constant(script, "COMM") == editor.COMM
    assert _constant(script, "PROTOCOL") == editor.PROTOCOL
    listen = _constant(script, "LISTEN")
    compile(listen, "LISTEN", "exec")
    assert "kilojoule.editor.listen()" in listen
    views = (ROOT / "jupyterlab" / "static" / "views.js").read_text(encoding="utf-8")
    asked = re.findall(r'\.ask\("([\w.]+)"', script + views)
    assert {"formulas.find", "snippets.insert", "homework.show", "settings.show", "run"} <= set(asked)
    for method in asked:
        assert method in editor.METHODS, method


def test_the_lists_of_steps_are_the_vs_code_extensions_own(shipped):
    # groups.js says what the Homework and Settings views list, for both
    assert "vscode/media/groups.js" in shipped[f"{FOLDER}/static"]
    groups = (ROOT / "vscode" / "media" / "groups.js").read_text(encoding="utf-8")
    views = (ROOT / "jupyterlab" / "static" / "views.js").read_text(encoding="utf-8")
    for source in ("homework.js", "settings.js", "steps.js"):
        assert 'require("../media/groups")' in (ROOT / "vscode" / "src" / source).read_text(encoding="utf-8")
    assert "root.kjGroups = made" in groups and "window.kjGroups" in views
    # every kind of thing a step does, one of the two views here does
    done = set(re.findall(r'case "([\w-]+)":', views)) | set(re.findall(r'act\.do === "([\w-]+)"', views))
    named = set(re.findall(r'\bdo: "([\w-]+)"', groups))
    assert named - {"nothing"} <= done, named - done
    # and each command line it runs, the kernel will start
    assert set(re.findall(r'module: "([\w.]+)", args: \["([\w-]+)"', groups)) == {tuple(line.split()) for line in editor.RUNNABLE}
    assert len(re.findall(r'module: "', groups)) == len(re.findall(r'module: "kilojoule", args: \["', groups))


def test_what_it_runs_in_the_kernel_leaves_no_name_there(script, monkeypatch):
    import comm

    class Manager:
        def register_target(self, name, opened):
            pass

    monkeypatch.setattr(comm, "get_comm_manager", Manager)
    names = {"__name__": "__main__"}
    exec(_constant(script, "LISTEN"), names)
    assert set(names) <= {"__name__", "__builtins__"}


def test_every_vs_code_color_the_pages_use_has_one_in_jupyterlab():
    used = set(re.findall(r"--vscode-[\w-]+", (ROOT / "vscode" / "media" / "page.css").read_text(encoding="utf-8")))
    given = set(re.findall(r"(--vscode-[\w-]+):", (ROOT / "jupyterlab" / "static" / "lab.css").read_text(encoding="utf-8")))
    # a button's border is left to its fallback, as in VS Code's default themes
    assert used - given == {"--vscode-button-border"}


def test_the_wheel_gives_the_extension_kilojoules_own_version(script):
    # in the repository both files say 0.0.0, a checkout's; setup.py writes the release's as the wheel is laid out
    import ast

    package = json.loads((ROOT / "jupyterlab" / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == _constant(script, "VERSION") == "0.0.0"
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert '"install_data": InstallData' in setup and re.search(r'\^\(  const VERSION = \)', setup)
    tree = ast.parse(setup)
    names = {"re": re}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "lab_version"], []), "setup.py", "exec"), names)
    lab_version = names["lab_version"]
    # as a JavaScript package writes a version
    assert [lab_version(v) for v in ("0.7.0", "0.7.0rc1", "0.6.1.dev350", "0.7.1.post2", "1.0", "0.7.0+local")] == [
        "0.7.0", "0.7.0-rc.1", "0.6.1-dev.350", "0.7.1-post.2", "1.0.0", "0.7.0"]
