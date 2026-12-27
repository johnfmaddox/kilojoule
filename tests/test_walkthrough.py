"""Walkthroughs (tools/build_walkthrough.py): the file, the cell at each step, and the page"""

import hashlib
import importlib.util
import re
from pathlib import Path

import nbformat
import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "build_walkthrough.py"

#: The page's text goes through markdown-it, which comes with the docs'
#: requirements (myst-parser), not the tests': where it's missing, as in
#: the Tests workflow, the tests that make a page are skipped.
makes_a_page = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("markdown_it", "mdit_py_plugins")),
    reason="markdown-it-py and mdit-py-plugins aren't installed (they come with the docs extra)")

SMALL = """---
cell: "%%showcalc"
---
# A small one

What is asked.

```python setup
import kilojoule as kj
a = 1
```

## First

Say $x$ first.

```python
z = x + y
```

## Second

```python above z
y = 2
```
```python top
x = 1
```

## Third

Nothing is added.
"""


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("build_walkthrough", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cells(tool, text):
    return [[line for line, _ in cell] for cell in tool.stages(tool.parse(text, "test"))]


def test_a_file_is_its_title_statement_setup_and_steps(tool):
    walkthrough = tool.parse(SMALL, "small")
    assert walkthrough.title == "A small one"
    assert walkthrough.statement == "What is asked."
    assert walkthrough.setup == "import kilojoule as kj\na = 1"
    assert walkthrough.cell == "%%showcalc"
    assert [step.title for step in walkthrough.steps] == ["First", "Second", "Third"]
    assert walkthrough.steps[0].text == "Say $x$ first."
    assert walkthrough.steps[1].adds == [("above", "z", "y = 2"), ("top", "", "x = 1")]


def test_the_cell_grows_where_each_block_says(tool):
    assert _cells(tool, SMALL) == [["z = x + y"], ["x = 1", "y = 2", "z = x + y"], ["x = 1", "y = 2", "z = x + y"]]


def test_only_a_steps_own_lines_are_new(tool):
    second = tool.stages(tool.parse(SMALL, "small"))[1]
    assert second == [("x = 1", True), ("y = 2", True), ("z = x + y", False)]
    assert not any(new for _, new in tool.stages(tool.parse(SMALL, "small"))[2])


def test_below_and_replace(tool):
    text = "# T\n## One\n```python\na = 1\nc = 3\n```\n## Two\n```python below a =\nb = 2\n```\n## Three\n```python replace c\nc = 4\nd = 5\n```\n"
    assert _cells(tool, text) == [["a = 1", "c = 3"], ["a = 1", "b = 2", "c = 3"], ["a = 1", "b = 2", "c = 4", "d = 5"]]


@pytest.mark.parametrize("block, says", [
    ("```python above q\nb = 2\n```", "no line of the cell"),
    ("```python above a\nb = 2\n```", "2 lines of the cell"),
])
def test_text_that_doesnt_mean_one_line_is_an_error(tool, block, says):
    text = f"# T\n## One\n```python\na = 1\na2 = 1\n```\n## Two\n{block}\n"
    with pytest.raises(tool.WalkthroughError, match=says):
        tool.stages(tool.parse(text, "test"))


@pytest.mark.parametrize("text, says", [
    ("## One\nwords\n", "no title"),
    ("# T\nwords\n", "no steps"),
    ("# T\n```python\na = 1\n```\n## One\n", "before the first step"),
    ("# T\n## One\n```python beside a\nb = 2\n```\n", "'beside'"),
    ("# T\n## One\n```python above\nb = 2\n```\n", "needs the start of the line"),
    ("# T\n## One\n```python top a\nb = 2\n```\n", "takes nothing after it"),
    ("# T\n## One\n```python\nb = 2\n", "isn't closed"),
])
def test_a_file_that_cant_be_built_says_why(tool, text, says):
    with pytest.raises(tool.WalkthroughError, match=says):
        tool.parse(text, "test")


def test_the_front_matters_title_is_the_pages(tool):
    walkthrough = tool.parse("---\ntitle: From the front\n---\n# In the text\nwords\n## One\n", "test")
    assert walkthrough.title == "From the front"
    assert walkthrough.statement == "words"


def test_a_step_stays_up_long_enough_to_read(tool):
    short, long = tool.Step("One", "A few words."), tool.Step("Two", "word " * 200)
    assert tool.seconds(short) == 5 and tool.seconds(long) == 14


@makes_a_page
def test_the_page_has_every_step_and_marks_what_is_new(tool):
    walkthrough = tool.parse(SMALL, "small")
    output = [nbformat.v4.new_output("display_data", data={"text/markdown": "\\begin{align}\n  z &= 3\n\\end{align}"})]
    page = tool.page(walkthrough, [output, output, output], "small.md")
    assert page.count('<section class="kj-step"') == 3
    assert not re.search(r"%%[A-Z]+%%", page)                   # every placeholder was filled in
    assert page.count('<span class="ln magic">') == 3           # the cell's first line, at each step
    assert page.count('<span class="ln new">') == 1 + 2 + 0     # the lines each step adds
    assert "\\begin{align}" in page and "What is asked." in page
    assert hashlib.sha256(SMALL.encode()).hexdigest() in page


@makes_a_page
def test_an_empty_cell_is_said_to_be_empty(tool):
    walkthrough = tool.parse("# T\n## One\nOnly words.\n", "test")
    assert tool.stages(walkthrough) == [[]]
    assert "Nothing yet" in tool.page(walkthrough, [None], "t.md")


def test_the_built_pages_are_their_files(tool):
    """Each docs/walkthroughs/*.md has its page, built from the file as it is now"""
    sources = sorted(tool.SOURCES.glob("*.md"))
    assert sources
    for source in sources:
        built = tool.BUILT / f"{source.stem}.html"
        assert built.exists(), f"{source.name} isn't built: run tools/build_walkthrough.py"
        text = source.read_text(encoding="utf-8").replace("\r\n", "\n")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() in built.read_text(encoding="utf-8"), (
            f"{source.name} changed after its page was built: run tools/build_walkthrough.py")
