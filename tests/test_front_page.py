"""The front page (docs/index.md) and the README still say what's true"""

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "build_front_page.py"


def _tool():
    spec = importlib.util.spec_from_file_location("build_front_page", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_front_page_holds():
    """Its counts are the library's, the cells and outputs it names exist,
    and the README's code is the examples'"""
    assert _tool().check() == []

