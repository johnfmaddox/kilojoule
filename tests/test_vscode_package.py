"""tools/build_vscode.py: what the Marketplace asks of the extension's package"""

import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not (ROOT / "vscode").is_dir(), reason="needs the repository's vscode folder")


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.delitem(sys.modules, "build_vscode", raising=False)
    import build_vscode

    with zipfile.ZipFile(build_vscode.build(tmp_path)) as made:
        return build_vscode, {name: made.read(name) for name in made.namelist()}


def test_pictures_have_web_addresses_and_are_in_the_repository(package):
    tool, files = package
    links = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", files["extension/README.md"].decode())
    assert len(links) == 5
    for link in links:
        assert link.startswith(tool.PICTURES + "images/")
        assert not link.endswith(".svg")  # not allowed there
        assert (ROOT / "vscode" / link.removeprefix(tool.PICTURES)).is_file()
    assert not any("images/" in name for name in files)


def test_the_parts_the_manifest_names_are_there(package):
    _, files = package
    manifest = files["extension.vsixmanifest"].decode()
    named = re.findall(r'Path="([^"]+)"', manifest) + re.findall(r"<(?:Icon|License)>([^<]+)<", manifest)
    assert named and set(named) <= set(files)


def test_the_files_package_json_names_are_there(package):
    _, files = package
    contributes = json.loads(files["extension/package.json"])["contributes"]
    named = [x[key] for kind, key in (("grammars", "path"), ("languages", "configuration")) for x in contributes[kind]]
    named += [v["icon"] for v in contributes["views"]["kilojoule"]]
    named += [r["entrypoint"]["path"] for r in contributes["notebookRenderer"]]
    for name in named:
        assert f"extension/{name.removeprefix('./')}" in files
        if name.endswith(".json"):
            json.loads(files[f"extension/{name.removeprefix('./')}"])


def test_a_markdown_cells_footnotes_have_the_marks_a_calculations_have():
    from kilojoule._showcalc import notes

    source = (ROOT / "vscode" / "media" / "footnotes.js").read_text(encoding="utf-8")
    single = re.search(r'const SINGLE = \[\.\.\."([^"]+)"\]', source).group(1)
    repeated = int(re.search(r"SINGLE\.slice\(0, (\d+)\)", source).group(1))
    assert [*single, *(2 * s for s in single[:repeated])] == [text for text, _ in notes.SYMBOLS]


@pytest.fixture
def instructor(package, tmp_path):
    tool, _ = package
    made = tool.build(tmp_path, tool.SOURCES[1])
    assert made.name.startswith("kilojoule-instructor-")
    with zipfile.ZipFile(made) as z:
        return {name: z.read(name) for name in z.namelist()}


def test_the_instructors_extension_needs_the_first_and_names_what_it_has(instructor):
    data = json.loads(instructor["extension/package.json"])
    manifest = instructor["extension.vsixmanifest"].decode()
    assert re.search(r'ExtensionDependencies" Value="johnfmaddox\.kilojoule"', manifest)
    contributes = data["contributes"]
    icons = [data["icon"], *(v["icon"] for v in contributes["views"]["kilojoule-instructor"]),
             *(c["icon"] for c in contributes["viewsContainers"]["activitybar"])]
    assert all(f"extension/{icon}" in instructor for icon in icons)
    commands = {c["command"] for c in contributes["commands"]}
    used = {item["command"] for menu in contributes["menus"].values() for item in menu}
    used |= set(re.findall(r"\(command:([\w.-]+)\)", json.dumps(contributes["viewsWelcome"])))
    assert used <= commands
    # its code asks the first extension for these
    first = (ROOT / "vscode" / "src" / "extension.js").read_text(encoding="utf-8")
    needed = set(re.findall(r"\b(?:shared|this\.kit)\.(StepsView|Checker|Kilojoule|findPython|ago|agreed|target)\b",
                            "".join(instructor[n].decode() for n in instructor if n.endswith(".js"))))
    given = re.search(r"api: 1, ([^\n]+),", first)[1]
    assert needed and needed <= set(given.split(", "))


def test_the_pages_html_goes_with_them(package):
    # src/view.js takes it from media/skeleton.js, which JupyterLab's extension shares
    _, files = package
    assert b"kjSkeleton" in files["extension/media/skeleton.js"]
    assert b'require("../media/skeleton")' in files["extension/src/view.js"]


def test_everybody_can_read_the_files_once_unpacked(tmp_path, monkeypatch):
    # an editor keeps each file's mode from the package; on Linux, installed for all
    # users (the exam server's image), a file of the owner's only left the extension unread
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.delitem(sys.modules, "build_vscode", raising=False)
    import build_vscode

    for source in build_vscode.SOURCES:
        with zipfile.ZipFile(build_vscode.build(tmp_path, source)) as made:
            assert made.testzip() is None
            for entry in made.infolist():
                assert entry.external_attr >> 16 == 0o644, entry.filename
                assert entry.compress_type == zipfile.ZIP_DEFLATED

