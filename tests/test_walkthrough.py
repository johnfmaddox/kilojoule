"""Walkthroughs (tools/build_walkthrough.py): the file, the cell at each step, and the page"""

import hashlib
import importlib.util
import re
from pathlib import Path

import nbformat
import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "build_walkthrough.py"


SMALL = """---
cell: "%%kilojoule"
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
    assert walkthrough.cell == "%%kilojoule"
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


def test_math_is_left_for_mathjax_and_a_dollar_can_be_a_dollar(tool):
    render = tool.markdown()
    assert render("Say that $\\overline{h}$ is unknown.") == "<p>Say that \\(\\overline{h}\\) is unknown.</p>\n"
    assert render("It costs \\$5 and \\$10.") == "<p>It costs $5 and $10.</p>\n"
    equation = render("\\begin{align}\n  h &= 3 < 4\n\\end{align}")
    assert equation == '<div class="kj-math">\\begin{align}\n  h &amp;= 3 &lt; 4\n\\end{align}</div>\n'
    assert "<p>" not in render("\\begin{align*}\n  a &= 1\n\\end{align*}\n\n\\begin{align}\n  b &= 2\n\\end{align}")


def test_a_page_needs_nothing_that_kilojoule_doesnt(tool):
    """The renderer is nbconvert's, which kiloJoule requires; markdown-it comes only with the docs' requirements"""
    source = TOOL.read_text(encoding="utf-8")
    assert "markdown_it" not in source and "mdit_py_plugins" not in source


NARRATED = """# T
## One

![narration](clips/My%20first.mp3)

Read this aloud.

```python
a = 1
```

## Two

Nothing is read here.
"""


def test_a_steps_recording_is_named_in_its_text_and_taken_out_of_it(tool):
    one, two = tool.parse(NARRATED, "test").steps
    assert one.voice == "clips/My first.mp3"          # %20 is a space, as in any Markdown link
    assert one.text == "Read this aloud."
    assert two.voice == "" and two.text == "Nothing is read here."


@pytest.mark.parametrize("text, says", [
    ("# T\n![narration](a.mp3)\n## One\nwords\n", "before the first step"),
    ("# T\n## One\n![narration](a.mp3)\n![narration](b.mp3)\n", "2 recordings"),
])
def test_a_recording_belongs_to_one_step(tool, text, says):
    with pytest.raises(tool.WalkthroughError, match=says):
        tool.parse(text, "test")


def test_a_picture_in_a_steps_text_is_not_a_recording(tool):
    step = tool.parse("# T\n## One\n![a plate](plate.png)\n", "test").steps[0]
    assert step.voice == "" and "plate.png" in step.text


def test_recordings_are_read_from_beside_the_file(tool, tmp_path):
    walkthrough = tool.parse(NARRATED, "test")
    with pytest.raises(tool.WalkthroughError, match="isn't at"):
        tool.voices(walkthrough, tmp_path)
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "My first.mp3").write_bytes(b"sound")
    assert tool.voices(walkthrough, tmp_path) == [("audio/mpeg", b"sound"), None]


def test_the_page_holds_a_steps_recording_and_a_button_to_hear_it(tool):
    walkthrough = tool.parse(NARRATED, "test")
    page = tool.page(walkthrough, [None, None], "t.md", [("audio/mpeg", b"sound"), None])
    assert page.count("<audio ") == 1 and page.count('class="kj-listen"') == 1
    assert 'src="data:audio/mpeg;base64,c291bmQ="' in page         # "sound", inside the page
    first, second = page.split('<section class="kj-step"')[1:]
    assert "<audio " in first and "<audio " not in second
    assert "My%20first" not in page and "Read this aloud." in page  # the link is gone, the text is the captions


def test_a_page_with_no_recordings_has_no_sound(tool):
    page = tool.page(tool.parse(SMALL, "small"), [None, None, None], "small.md")
    assert "<audio " not in page and 'class="kj-listen"' not in page


def test_each_step_says_where_it_is_for_a_page_read_alone(tool):
    """In the PDF a step is a page, which names the walkthrough and the step"""
    page = tool.page(tool.parse(SMALL, "small"), [None, None, None], "small.md")
    assert page.count('<p class="kj-where">') == 3
    assert '<span class="kj-where-title">A small one</span><span>Step 2 of 3</span>' in page


def test_the_pdfs_paper_is_asked_of_the_page(tool):
    assert tool.PAPERS == {"letter": "?print", "a4": "?print=a4"}
    player = tool.PLAYER.read_text(encoding="utf-8")
    assert 'asked.has("print")' in player and "size: A4 portrait" in player and "size: letter portrait" in player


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
