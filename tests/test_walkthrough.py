"""Walkthroughs written in Markdown (kilojoule/walkthrough/_page.py): the file, the cell at each step, and the page"""

import hashlib
import json
import re
from pathlib import Path

import nbformat
import pytest

from kilojoule.walkthrough import _page

ROOT = Path(__file__).resolve().parent.parent
SOURCES, BUILT = ROOT / "docs" / "walkthroughs", ROOT / "docs" / "_static" / "walkthroughs"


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
    return _page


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


def test_a_page_with_math_carries_mathjax_and_its_fonts(tool):
    """So its equations are set without the internet. A page with none carries nothing for them"""
    import base64
    import gzip

    page = tool.page(tool.parse(SMALL, "small"), [None, None, None], "small.md")
    packed, = re.findall(r'<script type="text/plain" id="kj-mathjax" data-source="https://[^"]+">([\w+/=]+)</script>', page)
    script = gzip.decompress(base64.b64decode(packed)).decode("utf-8")
    fonts = json.loads(re.match(r"window\.kjFonts = (\{.*\});\n", script).group(1))
    # every font its styles name is one of those that come with it
    assert set(re.findall(r"%%URL%%/(MathJax_[\w-]+)\.woff", script)) == set(fonts)
    assert all(base64.b64decode(font)[:4] == b"wOFF" for font in fonts.values())
    outside = re.sub(r"data-source=\"[^\"]+\"", "", page.replace(packed, ""))
    assert not re.search(r"(?:src|href)=\"https?:", outside)
    plain = tool.page(tool.parse("# T\n## One\nNo math, for \\$5.\n", "test"), [None], "t.md")
    assert 'id="kj-mathjax"' not in plain and len(plain) < 100_000


def test_a_page_needs_nothing_that_kilojoule_doesnt(tool):
    """The renderer is nbconvert's, which kiloJoule requires; markdown-it comes only with the docs' requirements"""
    source = Path(tool.__file__).read_text(encoding="utf-8")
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


def test_an_installed_browser_is_used_before_a_chromium(monkeypatch):
    here = {"chromium", "google-chrome"}
    monkeypatch.setattr(_page.shutil, "which", lambda name: f"/usr/bin/{name}" if name in here else None)
    monkeypatch.setattr(_page.Path, "is_file", lambda path: False)
    assert _page.browser() == "/usr/bin/google-chrome"
    here = {"chromium", "microsoft-edge"}
    assert _page.browser() == "/usr/bin/microsoft-edge"
    here = {"chromium"}
    assert _page.browser() == "/usr/bin/chromium" and _page.browser("chromium") == "/usr/bin/chromium"


def test_the_browser_is_given_the_pdfs_whole_path(tmp_path, monkeypatch):
    """A relative one it would read from a folder of its own"""
    class Asked(Exception):
        pass

    def browse(program, options, *_):
        raise Asked(*options)

    monkeypatch.setattr(_page, "browse", browse)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Asked) as asked:
        _page.handout(Path("notes.html"), 1, "browser")
    (printed,) = [option.partition("=")[2] for option in asked.value.args if option.startswith("--print-to-pdf")]
    assert Path(printed) == tmp_path / "notes.pdf"


def test_the_pdfs_paper_is_asked_of_the_page(tool):
    assert tool.PAPERS == {"letter": "?print", "a4": "?print=a4"}
    player = tool.PLAYER.read_text(encoding="utf-8")
    assert 'asked.has("print")' in player and "size: A4 portrait" in player and "size: letter portrait" in player


def test_an_empty_cell_is_said_to_be_empty(tool):
    walkthrough = tool.parse("# T\n## One\nOnly words.\n## Two\n```python\nx = 1\n```\n", "test")
    assert tool.stages(walkthrough)[0] == []
    first = tool.page(walkthrough, [None, None], "t.md").split('<section class="kj-step"')[1]
    assert "Nothing yet" in first


def test_a_walkthrough_with_no_code_is_slides(tool):
    # a step is its text, and its picture if it has one: no cell that stays empty from start to end
    walkthrough = tool.parse("# T\n## One\nOnly words.\n## Two\nMore words.\n", "test")
    page = tool.page(walkthrough, [None, None], "t.md")
    assert "Nothing yet" not in page and page.count('class="kj-work only-text"') == 2


def test_a_page_can_leave_mathjax_to_be_fetched(tool):
    walkthrough = tool.parse("# T\n## One\nAn equation, $x = 1$.\n## Two\nWords.\n", "test")
    carried = tool.page(walkthrough, [None, None], "t.md")
    fetched = tool.page(walkthrough, [None, None], "t.md", carried=False)
    assert len(carried) > len(fetched) + 500_000  # MathJax and its fonts
    assert f'<script type="text/plain" id="kj-mathjax" data-source="{tool.MATHJAX_SOURCE}"></script>' in fetched


def test_the_built_pages_are_their_files(tool):
    """Each docs/walkthroughs/*.md has its page, built from the file as it is now"""
    sources = sorted(SOURCES.glob("*.md"))
    assert sources
    for source in sources:
        built = BUILT / f"{source.stem}.html"
        assert built.exists(), f"{source.name} isn't built: run tools/build_walkthrough.py"
        text = source.read_text(encoding="utf-8").replace("\r\n", "\n")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() in built.read_text(encoding="utf-8"), (
            f"{source.name} changed after its page was built: run tools/build_walkthrough.py")


def test_the_built_pages_of_notebooks_are_their_cells(tool):
    """And each docs/walkthroughs/*.ipynb, whose outputs aren't part of what the page is made from"""
    from kilojoule.walkthrough import _notebook

    sources = sorted(SOURCES.glob("*.ipynb"))
    assert sources
    for source in sources:
        built = BUILT / f"{source.stem}-Walkthrough.html"
        assert built.exists(), f"{source.name} isn't built: run tools/build_walkthrough.py"
        assert tool.digest(_notebook.read(source).source) in built.read_text(encoding="utf-8"), (
            f"{source.name} changed after its page was built: run tools/build_walkthrough.py")


# ------------------------------------------------- what a step's lines show, and what changes with them


def _md(text):
    return [nbformat.v4.new_output("display_data", data={"text/markdown": text})]


def _line(number, text):
    return f"<!--kilojoule-line{{{number}}}-->\n\n{text}\n\n<!--/kilojoule-line-->\n\n"


def _align(*rows):
    return "\\begin{align}\n  " + "\\\\\n  ".join(rows) + "\n\\end{align}"


def test_a_line_keeps_its_number_from_step_to_step(tool):
    text = "# T\n## One\n```python\na = 1\nc = 3\n```\n## Two\n```python below a =\nb = 2\n```\n## Three\n```python replace c\nc = 4\n```\n"
    one, two, three = tool.tracked(tool.parse(text, "test"))
    assert one == [("a = 1", True, 1), ("c = 3", True, 2)]
    assert two == [("a = 1", False, 1), ("b = 2", True, 3), ("c = 3", False, 2)]
    assert three == [("a = 1", False, 1), ("b = 2", False, 3), ("c = 4", True, 4)]  # a line replaced is a new line


def test_the_kernel_is_asked_for_kilojoules_line_marks(tool):
    """The name the tool sets is kiloJoule's, and what kiloJoule writes is what the tool reads"""
    import inspect

    from kilojoule.display import _calculations

    assert _calculations._line_marks is False
    assert "_calculations as _shown" in inspect.getsource(tool.run) and "_shown._line_marks = True" in inspect.getsource(tool.run)
    written = inspect.getsource(_calculations.Calculations._mark_lines)
    assert "<!--kilojoule-line{{{lines}}}-->" in written and "<!--/kilojoule-line-->" in written
    found = tool.pieces(_line(2, _align("a &= 1")) + _line("3-4", _align("b &= 2")) + "**Unknowns**\n\n- $x$ isn't defined\n- $y$ isn't defined\n")
    assert [(piece.kind, piece.first, piece.last) for piece in found] == [
        ("math", 2, 2), ("math", 3, 4), ("text", 0, 0), ("item", 0, 0), ("item", 0, 0)]
    assert not any("kilojoule-line" in piece.text for piece in found)


def test_what_the_added_lines_show_is_marked_as_theirs(tool):
    render = tool.markdown()
    lines = [("a = 1", False, 1), ("b = a + 1", True, 2)]
    out = tool.shown(_md(_line(2, _align("a &= 1")) + _line(3, _align("b &= a + 1", "&= 2"))), render, lines)
    band = re.search(r'<div class="kj-part new">.*?</div>\s*</div>', out, re.S).group(0)
    assert "b &amp;= a + 1" in band and "a &amp;= 1" not in band
    assert "from the added lines" in band and "kilojoule-line" not in out
    # with no step before it to set it beside, nothing is said to have changed
    assert "kj-chg" not in out


def test_a_row_and_a_number_that_change_with_the_added_lines_are_marked(tool):
    from kilojoule import styles

    render = tool.markdown()
    unknown = styles.DEFAULTS["unknown"].apply("V")
    assert unknown != "V"
    before = (_md(_line(2, _align(f"Re &= \\frac{{ {unknown} \\cdot L }}{{ \\nu }}"))
                  + _line(3, _align("x &= 2 \\cdot L", "&= 2 \\cdot 0.5\\ \\mathrm{m}", "&= 1.0\\ \\mathrm{m}"))
                  + "**Unknowns**\n\n- $V$ isn't defined; used on line 2\n- $z$ isn't defined; used on line 3\n"),
              [("Re = V*L/nu", True, 1), ("x = 2*L", True, 2)])
    lines = [("L = Quantity(3, 'm')", True, 3), ("V = Quantity(4, 'm/s')", True, 4), *((t, False, n) for t, _, n in before[1])]
    after = _md(_line(2, _align("L &= 3\\ \\mathrm{m}")) + _line(3, _align("V &= 4\\ \\mathrm{m/s}"))
                + _line(4, _align("Re &= \\frac{ V \\cdot L }{ \\nu }", "&= \\frac{ 4 \\cdot 3 }{ 2 }", "&= 6.0"))
                + _line(5, _align("x &= 2 \\cdot L", "&= 2 \\cdot 3\\ \\mathrm{m}", "&= 6.0\\ \\mathrm{m}"))
                + "**Unknowns**\n\n- $z$ isn't defined; used on line 5\n- $w$ isn't defined; used on line 5\n")
    out = tool.shown(after, render, lines, before)
    marked = "\\class{kj-chg}{%s}"
    # a line that was there and has its numbers now: the rows it gained, not the one that only lost the unknown's mark
    assert "Re &amp;= \\frac{ V \\cdot L }{ \\nu }\\\\" in out
    assert "&amp;= " + marked % "\\frac{ 4 \\cdot 3 }{ 2 }" in out and "&amp;= " + marked % "6.0" in out
    # a row that says the same with another number: the number
    assert "x &amp;= 2 \\cdot L\\\\" in out
    assert "&amp;= 2 \\cdot " + marked % "3" + "\\ \\mathrm{m}" in out and "&amp;= " + marked % "6.0" + "\\ \\mathrm{m}" in out
    # a list's item that is new; one whose line only moved isn't, and they're still one list
    assert out.count("<ul>") == 1 and out.count('<span class="kj-chg">') == 1
    assert re.search(r'<li><span class="kj-chg"><span class="vh">changed: </span>\\\(w\\\) isn', out)
    assert "<li>\\(z\\) isn" in out


def test_marks_in_an_equation_leave_its_columns_and_its_tag_alone(tool):
    marked = "\\class{kj-chg}{%s}"
    assert tool._mark_row("  a_{1} &= b + 1 \\tag{2}") == "  " + marked % "a_{1}" + " &= " + marked % "b + 1" + " \\tag{2}"
    inside = "\\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}"
    assert tool._mark_row(f"  A &= {inside}") == "  " + marked % "A" + " &= " + marked % inside + " "
    assert tool._equation(_align(f"A &= {inside}", "&= 5"))[1] == [f"\n  A &= {inside}", "\n  &= 5\n"]
    # a number in a word, a unit's name or a length isn't a number of the equation's
    row = "&= 5.5\\times 10^{4}\\ \\mathrm{m}^{2} + \\text{line 3} + x_2 + \\hspace{2em} 7"
    assert [row[a:b] for a, b in tool._numbers(row)] == ["5.5\\times 10^{4}", "2", "7"]
    row = "{}^{\\bullet}\\mkern-1mu x + 2"
    assert [row[a:b] for a, b in tool._numbers(row)] == ["2"]


def test_a_name_that_only_lost_its_style_hasnt_changed(tool):
    """The styles are kiloJoule's own, whatever they are: the tool reads them, from the kernel or the defaults"""
    from kilojoule import styles

    found = tool.name_styles()
    assert found and all(missing for _, _, missing in found)  # by default only what has no value is styled
    unknown, design = styles.DEFAULTS["unknown"].apply("\\overline{h}"), styles.DEFAULTS["design"].apply("D_{o}")
    own = "\\mathrm{ \\underset{ air }{ k } }"
    assert tool._unmarked(f"{unknown} \\cdot {own} + {design}^{{2}}", found) == (f"\\overline{{h}} \\cdot {own} + D_{{o}}^{{2}}", 2)
    # another look, as a notebook's setup can give: read from the kernel as each role's "KJNAME"
    theirs = tool.name_styles({"unknown": "{\\color{gray}{{{}^{{\\color{#E07A2F}{\\bullet}}}\\mkern-1mu KJNAME}}}",
                               "solved": "{\\color{teal}{KJNAME}}", "known": "KJNAME"})
    assert [missing for _, _, missing in theirs] == [True, False]
    row = "{\\color{gray}{{{}^{{\\color{#E07A2F}{\\bullet}}}\\mkern-1mu T_{2}}}} &= {\\color{teal}{x}} + 300"
    assert tool._unmarked(row, theirs) == ("T_{2} &= x + 300", 1)
    assert [row[a:b] for a, b in tool._numbers(row)] == ["300"]


def test_an_output_that_isnt_markdown_is_marked_when_it_changes(tool):
    render = tool.markdown()
    said = lambda word: [nbformat.v4.new_output("stream", name="stdout", text=word + "\n")]  # noqa: E731
    lines = [("print(kind)", False, 1)]
    assert "kj-part" not in tool.shown(said("laminar"), render, lines, (said("laminar"), lines))
    out = tool.shown(said("turbulent"), render, lines, (said("laminar"), lines))
    assert out == '<div class="kj-part changed"><span class="vh">changed: </span><pre>turbulent</pre></div>'


def test_a_step_with_nothing_to_mark_shows_the_output_as_it_was_written(tool):
    render = tool.markdown()
    text = _line(2, _align("a &= 1")) + "Some words.\n\n- one\n\n- two\n"
    lines = [("a = 1", False, 1)]
    plain = render(_align("a &= 1") + "\n\nSome words.\n\n- one\n\n- two\n")
    strip = lambda page: re.sub(r"\s+", " ", page)  # noqa: E731
    assert strip(tool.shown(_md(text), render, lines, (_md(text), lines))) == strip(plain)


def test_the_page_says_what_its_marks_mean_where_it_has_them(tool):
    walkthrough = tool.parse(SMALL, "small")
    first = _md(_line(2, _align("z &= x + y")) + "**Unknowns**\n\n- $x$ isn't defined\n- $y$ isn't defined\n")
    rest = _md(_line(2, _align("x &= 1")) + _line(3, _align("y &= 2")) + _line(4, _align("z &= x + y", "&= 3")))
    page = tool.page(walkthrough, [first, rest, rest], "small.md")
    steps = [step.split("</section>")[0] for step in page.split('<section class="kj-step"')[1:]]
    key = lambda step: re.findall(r'<span class="kj-key (\w+)">([^<]+)</span>', step)  # noqa: E731
    assert key(steps[0]) == [("new", "from the added lines")]
    assert key(steps[1]) == [("new", "from the added lines"), ("changed", "changed by them")]
    assert "\\class{kj-chg}{3}" in steps[1] and steps[1].count('class="kj-part new"') == 1
    assert key(steps[2]) == [] and "kj-part" not in steps[2] and "kj-chg" not in steps[2]
    # \class is in one of the packages of the page's own MathJax, which aren't left out
    left_out = re.search(r'packages: \{ "\[-\]": \[([^\]]*)\]', page).group(1)
    assert '"html"' not in left_out and '"color"' not in left_out


def test_a_number_with_digits_set_back_is_one_number(tool):
    """4{\\color{gray}{42.46}}, as a course can show digits past the last certain one, is marked as a whole"""
    row = r"&= 4{\color{gray}{42.46}}\times 10^{2}\ \mathrm{W}"
    (start, end), = tool._numbers(row)
    assert row[start:end] == r"4{\color{gray}{42.46}}\times 10^{2}"


def test_a_long_statement_or_one_with_a_picture_can_be_folded_away(tool, tmp_path):
    """The statement is above every step: one that takes much of a window folds under the title"""
    from PIL import Image

    short = tool.parse(SMALL, "small")
    assert "kj-problem" not in tool.page(short, [None, None, None], "small.md").split("<body>")[1].split("<script>")[0]
    Image.new("RGB", (40, 30), "white").save(tmp_path / "sketch.png")
    pictured = tool.parse(SMALL.replace("What is asked.", "![The sketch](sketch.png)\n\nWhat is asked, $x$."), "small")
    page = tool.page(pictured, [None, None, None], "small.md", folder=tmp_path)
    assert '<details class="kj-problem" open><summary>The problem</summary><div class="kj-statement">' in page
    assert 'alt="The sketch"' in page and "data:image/png;base64," in page
    wordy = tool.parse(SMALL.replace("What is asked.", "What is asked. " * (tool.LONG // 3 + 1)), "small")
    assert '<details class="kj-problem" open>' in tool.page(wordy, [None, None, None], "small.md")
    # the page's script sets the statement's math, which is outside the steps, and prints it open
    player = tool.PLAYER.read_text(encoding="utf-8")
    assert "MathJax.typesetPromise([head])" in player and "if (problem) problem.open = true;" in player
    assert ".kj-statement p:has(> img:only-child) { float: right;" in player


def test_in_a_window_of_its_own_a_step_opens_at_what_it_adds(tool):
    """The cell and what kiloJoule shows end at the window's foot and are scrolled to what's new; not in a
    frame that sizes itself to the page, nor in a print of it. A picture of a step does it at the height the
    GIF allows, so one long step doesn't leave the others mostly blank."""
    import inspect

    player = tool.PLAYER.read_text(encoding="utf-8")
    assert 'if (window.parent === window && !asked.has("still") && !asked.has("print")) root.classList.add("fit");' in player
    assert ".capped .kj-out-box, .capped .kj-code > pre, .capped .kj-cells { position: relative; overflow-y: auto; }" in player
    assert '[view.querySelector(".kj-code > .kj-cells, .kj-code > pre"), fresh[1], ".ln.new"]' in player
    assert 'const foot = root.classList.contains("fit") ? window.innerHeight : cap;' in player
    assert 'if (!foot) { box.style.maxHeight = ""; continue; }' in player
    assert "?still&tall={STILL_TALLEST}" in inspect.getsource(tool.stills)
    # and a tour's picture is no taller than the window has room for; a deck's page sizes its own slides
    assert 'const alone = view.matches(".only-pic") && view.querySelector(".kj-pic");' in player
    assert "if (alone && !root.dataset.kjSlides) {" in player


def test_the_cells_run_beside_the_walkthroughs_file(tool):
    """So a kilojoule.toml above the file applies, as it would to a notebook there"""
    import inspect

    assert tool.parse(SMALL, "small").folder == ""  # a walkthrough that isn't a file's runs in an empty folder
    assert "kernel(notebook, walkthrough.folder or folder)" in inspect.getsource(tool.run)
    assert "walkthrough.folder = str(source.resolve().parent)" in inspect.getsource(tool.build)


def test_a_picture_shown_again_is_at_its_full_strength(tool, tmp_path):
    """Only what earlier steps uncovered is paler, and only beside something new: a tour that keeps one
    figure up doesn't wash it out"""
    _pictured(tmp_path)
    walkthrough = tool.parse("# Tour\n## One\n![The figure](view.png)\n\nLook here.\n"
                             "## Two\n![The figure](view.png)\n\nAnd here.\n"
                             "## Three\n![The figure](view.png#to-50)\n\nIts top again.\n", "tour")
    page = tool.page(walkthrough, [None, None, None], "t.md", None, tool.pictures(walkthrough, tmp_path), tmp_path)
    steps = [part.split("</section>")[0] for part in page.split('<section class="kj-step"')[1:]]
    assert all("--seen: 0%" in step for step in steps)


def test_what_a_cell_shows_is_compared_across_a_step_with_a_picture(tool, tmp_path):
    """A step's picture doesn't get in the way of marking what its lines changed since the step before"""
    _pictured(tmp_path)
    walkthrough = tool.parse(SMALL.replace("Say $x$ first.", "![Worked by hand](view.png#to-40)\n\nSay $x$ first."), "small")
    first = _md(_line(2, _align("z &= x + y")) + "**Unknowns**\n\n- $x$ isn't defined\n- $y$ isn't defined\n")
    rest = _md(_line(2, _align("x &= 1")) + _line(3, _align("y &= 2")) + _line(4, _align("z &= x + y", "&= 3")))
    page = tool.page(walkthrough, [first, rest, rest], "small.md", None, tool.pictures(walkthrough, tmp_path), tmp_path)
    steps = [part.split("</section>")[0] for part in page.split('<section class="kj-step"')[1:]]
    assert 'class="kj-pic kj-pic-1"' in steps[0] and "\\class{kj-chg}{3}" in steps[1]


# ------------------------------------------------- themes, languages, replaced lines and typing


SKETCH = """---
theme: lab
language: cpp
---
# A blinking light

Its text can have code in it:

```bash
## a comment, not a step
echo "hello"
```

## Set the pin

```cpp
int pin = 13;
void setup() { pinMode(pin, OUTPUT); }
```

## Move it

```cpp replace int pin
int pin = 12;
```
```output
moved < 1
```
"""


def _look(tool, walkthrough, folder):
    notes = []
    return tool.Look(walkthrough.theme, folder, notes.append), notes


def test_a_theme_is_found_above_the_file_and_comes_after_the_default_colors(tool, tmp_path):
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "lab.css").write_text(':root { --accent: #0b6e6e; --syntax: vs; --badge: "Lab"; }', encoding="utf-8")
    inside = tmp_path / "module" / "walkthroughs"
    inside.mkdir(parents=True)
    walkthrough = tool.parse(SKETCH, "test")
    look, notes = _look(tool, walkthrough, inside)
    made = tool.page(walkthrough, [None, None], "t.md", look=look)
    assert notes == [] and "--accent: #0b6e6e" in made
    # the page's own colors, what is worked out from a theme's, then the theme's own, so the last one wins
    assert made.index("--accent: #1f4e79") < made.index("color-mix(in srgb, var(--mark)") < made.index("--accent: #0b6e6e")
    assert look.formats["syntax"].style.__name__ == "VisualStudioStyle"


def test_a_theme_that_isnt_there_is_said_to_the_builder_and_not_in_the_page(tool, tmp_path):
    walkthrough = tool.parse(SKETCH.replace("lab", "nowhere"), "test")
    look, notes = _look(tool, walkthrough, tmp_path)
    made = tool.page(walkthrough, [None, None], "t.md", look=look)
    assert len(notes) == 1 and "themes/nowhere.css" in notes[0]
    assert "nowhere" not in made and "color-mix" not in made
    plain = tool.parse(SKETCH.replace("theme: lab\n", ""), "test")
    same = tool.page(plain, [None, None], "t.md")
    assert re.sub("[0-9a-f]{64}", "", made) == re.sub("[0-9a-f]{64}", "", same)


@pytest.mark.parametrize("name", ["", "default", "kiloJoule"])
def test_the_default_theme_needs_no_file(tool, tmp_path, name):
    notes = []
    assert not tool.Look(name, tmp_path, notes.append).themed and notes == []


def test_a_theme_cant_close_the_pages_styles(tool, tmp_path):
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "lab.css").write_text("</style><script>", encoding="utf-8")
    with pytest.raises(tool.WalkthroughError, match="CSS alone"):
        tool.Look("lab", tmp_path)


def test_a_syntax_style_pygments_doesnt_have_is_said(tool, tmp_path):
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "lab.css").write_text(":root { --syntax: nosuch; }", encoding="utf-8")
    notes = []
    tool.Look("lab", tmp_path, notes.append)
    assert len(notes) == 1 and "nosuch" in notes[0]


def test_code_in_another_language_is_colored_and_not_run(tool):
    walkthrough = tool.parse(SKETCH, "test")
    assert walkthrough.language == "cpp" and not walkthrough.runs and walkthrough.cell == ""
    assert [step.title for step in walkthrough.steps] == ["Set the pin", "Move it"]
    made = tool.page(walkthrough, [None, None], "t.md")
    first, second = made.split('<section class="kj-step"')[1:]
    assert '<span class="kt">int</span>' in first and "%%kilojoule" not in made.split("<body>")[1]
    assert "only-code" in first and "kj-out-box" not in first  # nothing to show: the code has the width
    assert "moved &lt; 1" in second and "What it shows" in second
    assert '<pre class="kj-snippet"><span class="c1">## a comment, not a step</span>' in made


def test_python_is_still_the_language_without_a_word(tool):
    walkthrough = tool.parse("# T\n## One\n```python\na = 1\n```\n```output\nnot taken\n```\n", "test")
    assert walkthrough.runs and walkthrough.steps[0].output == "" and "not taken" in walkthrough.steps[0].text


def test_a_course_can_bring_a_language_of_its_own(tool, tmp_path):
    (tmp_path / "languages").mkdir()
    (tmp_path / "languages" / "toy.py").write_text(
        "from pygments.lexer import RegexLexer\nfrom pygments.token import Keyword, Text\n"
        "class CustomLexer(RegexLexer):\n    tokens = {'root': [(r'go', Keyword), (r'[^g]+|g', Text)]}\n", encoding="utf-8")
    notes = []
    look = tool.Look("", tmp_path, notes.append)
    assert look.lines("go on", "toy") == ['<span class="k">go</span> on'] and notes == []
    assert look.lines("a < b", "unheard-of") == ["a &lt; b"]
    assert len(notes) == 1 and "languages/unheard-of.py" in notes[0]
    look.lines("again", "unheard-of")
    assert len(notes) == 1  # said once


def test_code_of_several_lines_is_read_whole(tool):
    look = tool.Look()
    lines = look.lines('a = """one\n\ntwo"""\n\nb = 1\n', "python")
    assert len(lines) == 6 and 'class="s2">two' in lines[2]
    assert "err" not in "".join(look.lines("x = 0  % the last line, a comment", "latex"))


def test_a_replaced_line_is_struck_in_its_step_alone(tool):
    text = SMALL.replace("Nothing is added.", "```python replace y = 2\ny = 25\n```\n\n## Fourth\n\nNothing is added.")
    walkthrough = tool.parse(text, "test")
    made = tool.page(walkthrough, [None] * 4, "t.md").split('<section class="kj-step"')[1:]
    assert ["ln old" in step for step in made] == [False, False, True, False]
    assert made[2].index("removed: ") < made[2].index("added: ")
    assert 'class="ln new" data-typed="5 6"' in made[2]  # only the 5 is typed


@pytest.mark.parametrize("old, new, typed", [
    ("nu  0.01;", "nu  0.001;", (7, 8)), ("(20 20 1)", "(40 40 1)", (1, 5)),
    ("f = 0.316*Re^(-1/4)", "g(x)", (0, 4)), ("a = 1  # b", "a = 1", (0, 5))])
def test_only_what_differs_in_a_line_is_typed(tool, old, new, typed):
    assert tool.retyped(old, new) == typed


def test_typing_can_be_left_out(tool):
    def made(front):
        return tool.page(tool.parse(f"---\n{front}\n---\n# T\n## One\nWords.\n", "test"), [None], "t.md")

    assert 'data-typing="off"' in made("typing: off") and 'data-typing="off"' not in made("typing: on")
    with pytest.raises(tool.WalkthroughError, match="on or off"):
        made("typing: slowly")


def test_a_page_built_by_another_tool_can_use_the_player(tool):
    """What a course's own builder calls: Look, bar, row and document"""
    look = tool.Look()
    made = tool.document("Title & more", tool.bar(["One", "Two <b>"]) + tool.row("x", "old"), "s.md", "0" * 64, look)
    assert "Title &amp; more" in made and made.count('class="kj-dot"') == 2 and "Two &lt;b&gt;" in made
    assert "%%" not in made.split("<style>")[1]


def _luminance(color):
    parts = [int(color[at:at + 2], 16) / 255 for at in (1, 3, 5)]
    red, green, blue = (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(one, other):
    light, dark = sorted((_luminance(one), _luminance(other)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("file", sorted((_page.COLORS).glob("*.css")), ids=lambda file: file.stem)
def test_words_can_be_read_in_every_theme_that_comes_with_the_tool(tool, file):
    notes = []
    look = tool.Look(file.stem, None, notes.append)
    assert notes == [] and look.themed and tool.themes()[file.stem]
    colors = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6});", look.colors))
    assert _contrast(colors["accent"], "#ffffff") >= 4.5  # a title on the page, and the words on a button
    assert min(_contrast("#1f2328", colors[name]) for name in ("new", "changed")) >= 7
    assert _contrast(colors["mark"], "#ffffff") >= 1.7 and colors["new"] != colors["changed"]
    if "code-paper" in colors:  # a dark panel says all of its colors
        assert {"code-ink", "code-quiet", "code-new", "code-flash"} <= set(colors) and "--syntax" in look.colors
        assert min(_contrast(colors[ink], colors[paper]) for ink in ("code-ink", "code-quiet")
                   for paper in ("code-paper", "code-new")) >= 3.5


def test_a_course_theme_comes_before_one_of_the_same_name(tool, tmp_path):
    assert "#1f5c3a" in tool.Look("Forest", tmp_path).colors  # as it comes, however it's capitalized
    (tmp_path / "themes").mkdir()
    (tmp_path / "themes" / "forest.css").write_text(":root { --accent: #004400; }", encoding="utf-8")
    assert tool.Look("forest", tmp_path).colors == ":root { --accent: #004400; }"


def test_the_guide_lists_the_themes_there_are(tool):
    guide = (ROOT / "docs" / "walkthroughs.md").read_text(encoding="utf-8")
    for name, words in tool.themes().items():
        assert f"| `{name}` | {words} |" in guide


def test_a_subscript_is_part_of_a_name_and_not_a_number(tool):
    row = r"h_{2} &= h_{1} + \frac{h_{2s} - h_{1}}{0.82} = 290.8 \times 10^{3}"
    assert [row[a:b] for a, b in tool._numbers(row)] == ["0.82", r"290.8 \times 10^{3}"]
    # so in a list of unknowns, the second one's line isn't taken for the first's when the first is found
    item = "- $h_{%d}$ isn't in the table; used on line %d"
    before = [tool.Piece("item", item % (1, 2)), tool.Piece("item", item % (2, 2))]
    after = [tool.Piece("item", item % (2, 4))]
    tool._compare(before, after, [])
    assert after[0].mark == ""
