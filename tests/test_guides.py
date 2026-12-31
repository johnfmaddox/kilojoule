"""Tests for tools/build_guides.py, which runs the examples in the guides and writes what they give
into the pages. Running a page needs a kernel and takes a while, so these test how a page is read
and how an output is written; ``python tools/build_guides.py --check`` runs the pages themselves."""

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_guides", ROOT / "tools" / "build_guides.py")
guides = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guides)

PAGE = """# A page

<!-- kj:setup
import kilojoule as kj
x = 1
-->

```python
y = 2*x
```

<!-- kj:output -->
> stale
<!-- kj:end -->

<!-- kj:skip -->
```python
this isn't run
```

<!-- kj:raises -->
```python
1/0
```

<!-- kj:output -->
<!-- kj:end -->

```text
not a cell
```

  ```python
  z = 3
  ```
"""


def test_a_page_is_read_as_its_cells_in_order():
    lines, cells = guides.read(PAGE)
    assert [c.source for c in cells] == ["import kilojoule as kj\nx = 1", "y = 2*x", "1/0", "  z = 3"]
    assert [c.shown for c in cells] == [False, True, True, True]
    assert [c.mark for c in cells] == [None, None, "raises", None]
    # each output's two comments, by line: what's between them is replaced
    first, last = cells[1].output
    assert lines[first] == guides.OUTPUT and lines[last] == guides.END and last - first == 2
    assert cells[0].output is None and cells[3].output is None


def test_a_hidden_cell_can_write_into_the_page_as_it_is():
    _, cells = guides.read("<!-- kj:setup\ndisplay(table)\n-->\n\n<!-- kj:output plain -->\n<!-- kj:end -->\n")
    assert cells[0].plain and not cells[0].shown and cells[0].output == (4, 5)


@pytest.mark.parametrize("page, message", [
    ("<!-- kj:output -->\n<!-- kj:end -->\n", "doesn't follow a cell"),
    ("```python\nx = 1\n```\n<!-- kj:output -->\n", "with no"),
    ("```python\nx = 1\n", "doesn't end"),
    ("<!-- kj:setup\nx = 1\n", "with no `-->`"),
    ("```python\nx = 1\n```\n<!-- kj:output -->\n<!-- kj:end -->\n<!-- kj:output -->\n<!-- kj:end -->\n", "doesn't follow a cell"),
])
def test_a_page_written_wrong_stops_the_build(page, message):
    with pytest.raises(SystemExit, match=message):
        guides.read(page)


def test_an_equation_block_becomes_dollar_math():
    text = "#### Heat added\n\n\\begin{align}\n  Q &= m \\\\\n    &= 2\\ \\mathrm{kg}\n\\end{align}\n\n\n\nText with $x$."
    assert guides.equations(text) == ("**Heat added**\n\n$$\n\\begin{aligned}\n  Q &= m \\\\\n    &= 2\\ \\mathrm{kg}\n"
                                      "\\end{aligned}\n$$\n\nText with $x$.")


def test_a_solutions_steps_are_gathered_in_the_docs_math():
    text = "\\begin{gather}\n  a = b \\notag \\\\\n  \\begin{aligned}\n    c &= d \\\\\n    &= e\n  \\end{aligned}\n\\end{gather}"
    assert guides.equations(text) == ("$$\n\\begin{gathered}\n  a = b \\\\\n  \\begin{aligned}\n    c &= d \\\\\n    &= e\n"
                                      "  \\end{aligned}\n\\end{gathered}\n$$")


def test_a_labeled_equations_number_is_written_where_it_goes():
    text = ("See <!--kilojoule-eqref{eq:a}-->(1)<!--/kilojoule-eqref-->.\n\n"
            "\\begin{align}\n  Q &= \\boxed{ 2 } \\tag{1} %kilojoule-label{eq:a}\n\\end{align}")
    out = guides.equations(text)
    assert out.startswith("See (1).") and "\\boxed{ 2 } \\qquad (1)\n\\end{aligned}" in out
    assert "\\tag" not in out and "kilojoule-" not in out
    text = "\\begin{align}\n  Q &= m \\tag{1} %kilojoule-label{eq:a}\n  \\\\\n    &= 2 \\notag\n\\end{align}"
    assert guides.equations(text) == "$$\n\\begin{aligned}\n  Q &= m \\qquad (1) \\\\\n    &= 2\n\\end{aligned}\n$$"


def test_a_table_becomes_a_markdown_table():
    html = ('<table border="1" class="dataframe"><caption>State Properties</caption><thead><tr><th></th>'
            "<th>$T$ [°C]</th><th>$p$ [kPa]</th></tr></thead><tbody><tr><th>1</th><td>25.00</td><td>100.0</td></tr>"
            "<tr><th>2s</th><td>180.0</td><td>a|b</td></tr></tbody></table>")
    assert guides.table(html).split("\n") == [
        "**State Properties**", "",
        "|   | $T$ [°C] | $p$ [kPa] |", "| --- | --- | --- |",
        "| 1 | 25.00 | 100.0 |", "| 2s | 180.0 | a\\|b |"]
    # one it can't write as rows and columns is left as HTML
    assert guides.table('<table><tr><td colspan="2">x</td></tr><tr><td>1</td><td>2</td></tr></table>') is None
    assert guides.table("<p>no table</p>") is None


def _display(**data):
    return SimpleNamespace(output_type="display_data", data=data)


def test_what_a_cell_gives_is_written_as_a_callout():
    pictures = {}
    outputs = [
        _display(**{"text/markdown": "\\begin{align}\n  x &= 1\n\\end{align}"}),
        SimpleNamespace(output_type="stream", name="stdout", text="\x1b[31mprinted\x1b[0m 0.7.0.dev3\n"),
        _display(**{"image/png": "aGVsbG8="}),
        _display(**{"text/html": '<figure style="x"><img src="data:image/png;base64,d29ybGQ=" alt="a">'
                                 "<figcaption>T-s diagram</figcaption></figure>"}),
    ]
    lines = guides.written("page", 3, outputs, "0.7.0.dev3", pictures)
    assert lines[:2] == ["> [!example] Output", ">"]
    assert all(line == ">" or line.startswith("> ") for line in lines)
    body = "\n".join(line[2:] for line in lines[1:])
    assert "$$\n\\begin{aligned}\n  x &= 1\n\\end{aligned}\n$$" in body
    # the working copy's version reads as the release's, and color codes are gone
    assert f"```text\nprinted {guides.release()}\n```" in body
    assert "![What the cell draws](_static/guides/page-3.png)" in body
    assert "![T-s diagram](_static/guides/page-3-2.png)\n\n*T-s diagram*" in body
    assert pictures == {"page-3.png": b"hello", "page-3-2.png": b"world"}
    # with `plain`, the Markdown goes in as it is
    assert guides.written("page", 1, outputs[:1], "x", {}, plain=True)[0] == "$$"


def test_an_output_of_latex_alone_is_written_as_math():
    # kj.Summary() in a plain cell displays LaTeX, with the object's own text beside it
    output = _display(**{"text/latex": "\n\\begin{align}{ V }&={ 1\\ \\mathrm{l} }\\end{align}\n",
                         "text/plain": "<IPython.core.display.Latex object>"})
    lines = guides.written("page", 1, [output], "x", {})
    assert lines == ["> [!example] Output", ">",
                     "> $$", "> \\begin{aligned}{ V }&={ 1\\ \\mathrm{l} }\\end{aligned}", "> $$"]


def test_an_error_is_shown_with_its_notes():
    output = SimpleNamespace(output_type="error", ename="ZeroDivisionError", evalue="division by zero", traceback=[
        "\x1b[31m---\x1b[0m", "Traceback (most recent call last)", "Cell In[1], line 1",
        "\x1b[31mZeroDivisionError\x1b[0m: division by zero", "in this %%kilojoule statement:", "2\tx = 1/0"])
    assert guides.error(output) == "ZeroDivisionError: division by zero\nin this %%kilojoule statement:\n2\tx = 1/0"


def test_an_error_in_a_kilojoule_cell_is_shown_whole():
    from kilojoule._errors import HEADING

    output = SimpleNamespace(output_type="error", ename="ZeroDivisionError", evalue="division by zero", traceback=[
        f"{HEADING}: ...\n",
        "\x1b[36mCell\x1b[39m \x1b[32mIn[1]\x1b[39m, line 2\n----> 2 x = 1/0\n            ^^^\n",
        "\x1b[31mZeroDivisionError\x1b[39m: division by zero"])
    assert guides.error(output) == (
        f"{HEADING}: ...\n\nCell In[1], line 2\n----> 2 x = 1/0\n            ^^^\n\nZeroDivisionError: division by zero")


def test_a_cell_that_gives_nothing_cant_have_an_output():
    with pytest.raises(SystemExit, match="gives nothing to show"):
        guides.written("page", 1, [], "x", {})


def test_the_guides_markers_are_well_formed_and_their_pictures_exist():
    built = [p for p in sorted((ROOT / "docs").glob("*.md")) if "<!-- kj:output" in p.read_text(encoding="utf-8")]
    assert {"calculations.md", "units.md", "setup.md", "names.md", "equations.md"} <= {p.name for p in built}
    for path in built:
        text = path.read_text(encoding="utf-8")
        _, cells = guides.read(text)  # raises if a marker is misplaced
        shown = [c for c in cells if c.output is not None]
        assert shown, path.name
        # no output is still empty: the page was built
        lines = text.split("\n")
        for cell in shown:
            first, last = cell.output
            assert last > first + 1, f"{path.name}, line {first + 1}: an output that was never built"
        for picture in re.findall(r"\]\((_static/guides/[^)]+)\)", text):
            assert (ROOT / "docs" / picture).is_file(), f"{path.name}: {picture}"


def test_a_callouts_title_has_an_empty_line_after_it():
    # GitHub shows a callout with a title as a quote, and ran the title into the first line, math and all
    run_in = [f"{path.name}: {title}" for path in sorted(guides.DOCS.rglob("*.md"))
              for title in re.findall(r"^(> ?\[!\w+\][+-]? +\S.*)\n> *\S", path.read_text(encoding="utf-8"), re.M)]
    assert run_in == []


def test_math_is_written_so_github_draws_it():
    # GitHub takes the backslash off punctuation in an equation: \% then starts a comment, and \, is a comma
    assert guides.github_math(r"$x = 2\,\%$ of $\{a\,b\}$") == r"$x = 2\thinspace\verb!%!$ of $\lbrace a\thinspace b\rbrace$"
    assert guides.github_math(r"$78\ \mathrm{\%}$, $\mathrm{humid\_air}$") == r"$78\ \verb!%!$, $\verb!humid_air!$"
    # written once, it stays as it is
    assert guides.github_math(r"$K \, d \,  \begin{x}$") == r"$K \thinspace d \thinspace\begin{x}$"
    assert guides.github_math(r"$K \thinspace d \thinspace\begin{x}$") == r"$K \thinspace d \thinspace\begin{x}$"
    # two of `}_{` in a line of text would be italics; an equation of its own is left alone
    assert guides.github_math(r"$\dot{m}_{a}$ $$\dot{m}_{a}$$") == r"$\dot{m}_ {a}$ $$\dot{m}_{a}$$"
    # a row's \\ stays whole only at the end of a line, which in a callout starts with the callout's mark
    assert guides.github_math("> $$\n> a &= 1\\\\{ b } &= 2 \\\\\n> $$") == "> $$\n> a &= 1\\\\\n> { b } &= 2 \\\\\n> $$"
    assert guides.github_math(r"$\omega$ [kg$_\mathrm{w}$/kg$_\mathrm{a}$]") == (
        r"$\omega$ [ $\mathrm{kg}_ {\mathrm{w}}/\mathrm{kg}_ {\mathrm{a}}$ ]")
    code = "`$\\,$` <!-- $\\,$ -->\n\n> ```python\n> f'$\\,{x}$'\n> ```\n"
    assert guides.github_math(code) == code


def test_every_pages_math_is_drawn_on_github():
    for path in sorted(guides.DOCS.glob("*.md")) + sorted((guides.DOCS / "walkthroughs").rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert guides.github_math(text) == text, f"{path.name}: write its math as github_math does"
        inline = re.sub(f"{guides._CODE}|\\$\\$.*?\\$\\$", "", text, flags=re.S | re.M)
        assert not re.search(r"\$[^$\n]*\\begin", inline), f"{path.name}: math with a \\begin has to be $$ math"
