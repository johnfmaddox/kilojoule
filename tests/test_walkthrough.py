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


def test_a_picture_on_its_own_line_is_the_steps_picture_not_a_recording(tool):
    step = tool.parse("# T\n## One\n![A plate](plate.png)\n\nWords.\n", "test").steps[0]
    assert step.voice == "" and step.picture == ("A plate", "plate.png", 100)
    assert step.text == "Words."


PICTURED = """# T

The plate ![sketch](sketch.png) in a breeze.

## One

![Worked by hand](hand/My%20page.png#to-40)

First part, with ![a mark](mark.png) in the text.

```python
a = 1
```

## Two

![Worked by hand](hand/My%20page.png#to-100)

```python
b = 2
```

## Three

![The view](view.png)
"""

def _png(width=2, height=4):
    """A small picture's bytes (Pillow comes with Matplotlib, which kiloJoule requires)"""
    import io

    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(data, "PNG")
    return data.getvalue()


PNG = _png()   # 2 wide, 4 high


def test_a_steps_picture_says_how_far_down_it_shows(tool):
    one, two, three = tool.parse(PICTURED, "test").steps
    assert one.picture == ("Worked by hand", "hand/My page.png", 40)
    assert two.picture == ("Worked by hand", "hand/My page.png", 100)
    assert three.picture == ("The view", "view.png", 100)
    assert one.text == "First part, with ![a mark](mark.png) in the text."   # one inside a sentence stays there


@pytest.mark.parametrize("text, says", [
    ("# T\n## One\n![a](a.png)\n![b](b.png)\n", "2 pictures"),
    ("# T\n## One\n![a](a.png#half)\n", "it's #to-N"),
    ("# T\n## One\n![a](a.png#to-0)\n", "it's #to-N"),
    ("# T\n## One\n![a](a.png#to-140)\n", "it's #to-N"),
])
def test_a_step_shows_one_picture_as_far_as_a_percent(tool, text, says):
    with pytest.raises(tool.WalkthroughError, match=says):
        tool.parse(text, "test")


def _pictured(tmp_path):
    (tmp_path / "hand").mkdir()
    for name in ("sketch.png", "mark.png", "view.png", "hand/My page.png"):
        (tmp_path / name).write_bytes(PNG)


def test_pictures_are_read_once_from_beside_the_file(tool, tmp_path):
    walkthrough = tool.parse(PICTURED, "test")
    with pytest.raises(tool.WalkthroughError, match="isn't at"):
        tool.pictures(walkthrough, tmp_path)
    _pictured(tmp_path)
    found = tool.pictures(walkthrough, tmp_path)
    assert list(found) == ["hand/My page.png", "view.png"]
    assert found["view.png"] == ("image/png", PNG, 2, 4)


def test_the_page_holds_a_picture_once_and_shows_it_as_far_as_each_step_says(tool, tmp_path):
    _pictured(tmp_path)
    walkthrough = tool.parse(PICTURED, "test")
    page = tool.page(walkthrough, [None, None, None], "t.md", None, tool.pictures(walkthrough, tmp_path), tmp_path)
    assert page.count(".kj-pic-1 { background-image:") == 1 and page.count(".kj-pic-2 { background-image:") == 1
    one, two, three = [part.split("</section>")[0] for part in page.split('<section class="kj-step"')[1:]]
    # the top 40% of a picture 2 by 4, none of it shown before; then all of it, 40% of it shown before
    assert 'class="kj-pic kj-pic-1"' in one and "aspect-ratio: 2 / 1.6; --seen: 0%" in one
    assert 'class="kj-pic kj-pic-1"' in two and "aspect-ratio: 2 / 4; --seen: 40%" in two
    assert 'aria-label="Worked by hand, its top 40%"' in one and 'aria-label="Worked by hand"' in two
    # each is beside the cell, which has lines by then
    for step in (one, two, three):
        assert 'class="kj-work with-pic"' in step and "kj-out-box" in step
    assert 'class="kj-pic kj-pic-2"' in three and 'aria-label="The view"' in three


def test_steps_with_pictures_and_no_code_are_a_tour(tool, tmp_path):
    """A guide to an interface: each step is its picture, with no cell beside it"""
    _pictured(tmp_path)
    walkthrough = tool.parse("# Tour\n## One\n![The first view](view.png)\n\nLook here.\n"
                             "## Two\n![The second view](sketch.png)\n", "tour")
    assert tool.stages(walkthrough) == [[], []]
    page = tool.page(walkthrough, [None, None], "tour.md", None, tool.pictures(walkthrough, tmp_path), tmp_path)
    for step in [part.split("</section>")[0] for part in page.split('<section class="kj-step"')[1:]]:
        assert 'class="kj-work only-pic"' in step and "kj-pic" in step
        assert "kj-out-box" not in step and "kj-code" not in step and "Nothing yet" not in step


def test_pictures_in_the_text_go_inside_the_page(tool, tmp_path):
    _pictured(tmp_path)
    walkthrough = tool.parse(PICTURED, "test")
    page = tool.page(walkthrough, [None, None, None], "t.md", None, tool.pictures(walkthrough, tmp_path), tmp_path)
    assert page.count('<img src="data:image/png;base64,') == 2      # the statement's sketch and the step's mark
    assert "sketch.png" not in page and "mark.png" not in page
    (tmp_path / "mark.png").unlink()
    with pytest.raises(tool.WalkthroughError, match="mark.png in its text isn't at"):
        tool.page(walkthrough, [None, None, None], "t.md", None, {}, tmp_path)


def test_a_picture_on_the_web_is_left_where_it_is(tool, tmp_path):
    walkthrough = tool.parse("# T\n## One\nSee ![a](https://example.org/a.png) here.\n", "test")
    assert 'src="https://example.org/a.png"' in tool.page(walkthrough, [None], "t.md", None, {}, tmp_path)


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
