"""The install page (docs/install.md) still says what pyproject.toml says"""

import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "install.md").read_text(encoding="utf-8")
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _section(heading):
    """The page's text under `heading`, up to the next heading of its level or above"""
    level = len(heading) - len(heading.lstrip("#"))
    start = PAGE.index(heading + "\n")
    rest = PAGE[start + len(heading):]
    end = re.search(rf"^#{{1,{level}}} ", rest, re.M)
    return rest[:end.start()] if end else rest


def test_the_page_names_the_python_the_package_needs():
    needs = PROJECT["requires-python"].removeprefix(">=")
    assert f"**Python {needs} or later.**" in PAGE
    # the commands that pick a Python pick that one
    for command in (f"uv init --bare --python {needs}", f"py -{needs} -m venv .venv", f"python{needs} -m venv .venv",
                    f"python={needs}"):
        assert command in PAGE


def test_the_extras_listed_are_the_packages_extras():
    rows = re.findall(r"^\| `(\w+)` \|", _section("### Python packages"), re.M)
    assert sorted(rows) == sorted(PROJECT["optional-dependencies"])


def test_a_package_named_for_an_extra_is_one_it_installs():
    listed = {"widgets": ["ipywidgets"], "grading": ["pypdf", "openpyxl"], "scan": ["pypdf", "zxing-cpp", "pypdfium2"],
              "course": ["PyYAML"], "jupyter": ["jupyter-resource-usage"]}
    table = _section("### Python packages")
    for extra, packages in listed.items():
        row = re.search(rf"^\| `{extra}` \|.*$", table, re.M).group(0)
        installs = [re.split(r"[<>=!~ ;]", r)[0].lower() for r in PROJECT["optional-dependencies"][extra]]
        for package in packages:
            assert package in row
            assert package.lower() in installs


def test_the_teaching_extra_is_the_coursework_ones_together():
    assert PROJECT["optional-dependencies"]["teaching"] == ["kilojoule[grading,scan,course]"]
    row = re.search(r"^\| `teaching` \|.*$", _section("### Python packages"), re.M).group(0)
    assert all(f"`{extra}`" in row for extra in ("grading", "scan", "course"))


def test_the_command_it_checks_with_is_the_packages():
    assert "kilojoule" in PROJECT["scripts"]
    assert "kilojoule --version" in PAGE


# ---------------------------------------------------------------- tools/test_windows_install.py, which tries the page

@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import test_windows_install

    return test_windows_install


def test_the_sandbox_runs_the_pages_own_commands(tool):
    install, update, without_asking = tool.miktex_steps()
    assert install.startswith("winget install --id MiKTeX.MiKTeX")
    assert update == "miktex packages update"
    assert without_asking == "initexmf --set-config-value=[MPM]AutoInstall=yes"
    assert tool.uv_step().endswith('install.ps1 | iex"')


def test_the_sandbox_can_write_only_the_results(tool, tmp_path):
    settings = ET.fromstring(tool.sandbox(tmp_path / "a & b", tmp_path / "results"))
    folders = {f.findtext("HostFolder"): f.findtext("ReadOnly") for f in settings.iter("MappedFolder")}
    assert folders == {str(tmp_path / "a & b"): "true", str(tmp_path / "results"): "false"}
    assert settings.findtext("LogonCommand/Command").endswith(r"C:\kit\check.ps1'")


def test_windows_powershell_can_read_the_sandboxs_script(tool):
    # it reads a file with no byte-order mark in the computer's own code page
    assert (tool.SCRIPTS / "check.ps1").read_bytes().isascii()
