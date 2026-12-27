"""The install page (docs/install.md) still says what pyproject.toml says"""

import re
import tomllib
from pathlib import Path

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


def test_the_command_it_checks_with_is_the_packages():
    assert "kilojoule" in PROJECT["scripts"]
    assert "kilojoule --version" in PAGE
