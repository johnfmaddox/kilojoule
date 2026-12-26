"""tools/build_vscode.py: what the Marketplace asks of the extension's package"""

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
    assert len(links) == 3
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
