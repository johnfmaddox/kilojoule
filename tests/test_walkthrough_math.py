"""How a walkthrough's page sets an equation wider than its panel (kilojoule/walkthrough/player.html), in a browser"""

import html
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import nbformat
import pytest

from kilojoule.walkthrough import _page

TERM = r"\frac{12.5\ \mathrm{W}}{\mathrm{m}^{2}}"
LONG = r"1.234\ \mathrm{kW} \cdot 5.678\ \mathrm{m} \cdot 9.012\ \mathrm{K}"

EQUATIONS = {
    "narrow": r"\begin{align} x &= a + b \end{align}",
    "a little wide": r"\begin{align} x &= " + " + ".join([TERM] * 8) + r" \end{align}",
    "steps in a row": r"\begin{align} x &= f\left(a, b\right) = " + " + ".join([TERM] * 12) + r" = 42 \end{align}",
    "a sum": r"\begin{align} x &= " + " + ".join([TERM] * 20) + r" \\ &= 42 \end{align}",
    "a product": r"\begin{align} x &= " + r" \cdot ".join([LONG] * 5) + r" \end{align}",
    "arguments": r"\begin{align} x &= \mathrm{f}\left( " + ", ".join(f"a_{{{n}}} = {LONG}" for n in range(6)) + r" \right) \end{align}",
    "a fraction": r"\begin{align} x &= \frac{" + " + ".join([LONG] * 5) + r"}{b + c} \end{align}",
    "a power": r"\begin{align} x &= {\left( \frac{" + " + ".join([LONG] * 5) + r"}{b} \right)}^{\frac{1}{4}} \end{align}",
    "a root": r"\begin{align} x &= \sqrt{" + " + ".join([LONG] * 5) + r"} \end{align}",
    "two sides": r"\begin{align} a &= b \\ " + " + ".join([LONG] * 3) + " &= " + " + ".join([LONG] * 3) + r" \end{align}",
    "marked": r"\begin{align} x &= \class{kj-chg}{" + " + ".join([TERM] * 9) + " = " + " + ".join([TERM] * 9) + r"} \end{align}",
    "a step and its note": (r"\begin{gather} \begin{aligned} y &= " + " + ".join([TERM] * 11)
                            + r" \qquad \text{(putting the constants in)} \end{aligned} \\ y = 2 \end{gather}"),
    "a matrix": r"\begin{align} x &= \begin{pmatrix}" + " & ".join(["1234.5678"] * 24) + r"\end{pmatrix} \end{align}",
    "numbered": r"\begin{align} x &= " + " + ".join([TERM] * 20) + r" \tag{7} \end{align}",
    "in a sentence": r"In general $y = " + " + ".join([TERM] * 24) + "$, for any of them.",
    "in a list": r"- where $z = \left( " + " + ".join([TERM] * 24) + r" \right)$ is the other",
    "no environment": r"$$ x = " + " + ".join([TERM] * 20) + " $$",
}

#: what the page says of its equations, when they're set: for each, how far it goes past its panel, how much of its
#: size it kept, the text of each line it was broken into, and whether it says all it said, in the same marks
ASK = r"""<script>
(async () => {
  const root = document.documentElement, wait = (time) => new Promise((done) => setTimeout(done, time));
  while (!root.dataset.ready || !window.MathJax || !MathJax.startup.document) await wait(50);
  const said = (node, marks = "") => !node.childNodes ? "" : node.isKind("mspace") ? "" : node.isToken
    ? node.getText().trim() && node.getText().trim() + marks
    : node.childNodes.map((kid) => said(kid, node.attributes && node.attributes.getExplicit("class") ? marks + "'" : marks)).join("");
  const lines = (node) => !node.childNodes ? [] : node.isKind("mtable") && node.attributes.getExplicit("columnalign") === "left"
    ? node.childNodes.flatMap((row) => { const inside = lines(row.childNodes[0]); return inside.length ? [inside] : [said(row)]; })
    : node.childNodes.flatMap(lines);
  const all = () => [...MathJax.startup.document.math].filter((item) => item.typesetRoot.closest(".kj-step") === document.querySelector(".kj-step")).map((item) => {
    const box = item.typesetRoot.closest(".kj-out-box"), edge = box.getBoundingClientRect(), style = getComputedStyle(box);
    const equation = item.typesetRoot, now = parseFloat(getComputedStyle(equation).fontSize);
    return { past: equation.querySelector("mjx-math").getBoundingClientRect().right - edge.right + parseFloat(style.paddingRight),
             page: document.getElementById("kj-app").clientWidth, size: now / parseFloat(equation.dataset.size), lines: lines(item.root),
             same: !item.kjWhole || said(item.root) === said(item.kjWhole), height: equation.getBoundingClientRect().height };
  });
  const found = [all()];
  for (const width of WIDTHS) {  // away from the step and back, for the page to set it again
    document.getElementById("kj-app").style.width = width + "px";
    for (const way of ["kj-next", "kj-back"]) { document.getElementById(way).click(); await wait(300); }
    found.push(all());
  }
  const told = document.createElement("pre");
  told.id = "found";
  told.textContent = JSON.stringify(found);
  document.body.append(told);
})();
</script>"""


def _without(reason):
    """No browser to ask: the tests are skipped, or fail where there has to be one (KILOJOULE_BROWSER_TESTS=required)"""
    if os.environ.get("KILOJOULE_BROWSER_TESTS") == "required":
        pytest.fail(reason)
    pytest.skip(reason)


def _asked(folder, query, window, widths=()):
    """The page with all of EQUATIONS in it, opened in the browser: {name: what it says of it}, for each width it's given"""
    program = _page.browser()
    if program is None:
        _without("needs Edge or Chrome")
    walkthrough = _page.parse("# Wide\n\n## One\n\n```python\nx = 1\n```\n\n## Two\n\nNothing is added.\n", "wide")
    shown = nbformat.v4.new_output("display_data", {"text/markdown": "\n\n".join(EQUATIONS.values())})
    page = Path(folder) / "wide.html"
    page.write_text(_page.page(walkthrough, [[shown], [shown]], "wide.md").replace(
        "</body>", ASK.replace("WIDTHS", json.dumps(list(widths))) + "</body>"), encoding="utf-8")
    dump, log = Path(folder) / "dump.html", Path(folder) / "log.txt"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile, open(dump, "wb") as file, open(log, "wb") as errors:
        asked = subprocess.Popen([program, "--headless=new", *_page.PLAIN, f"--user-data-dir={profile}", f"--window-size={window},900",
                                  "--virtual-time-budget=20000", "--dump-dom", page.resolve().as_uri() + query],
                                 stdout=file, stderr=errors, start_new_session=True)
        until = time.monotonic() + 120
        while b"</html>" not in dump.read_bytes() and time.monotonic() < until and asked.poll() in (None, 0):
            time.sleep(0.1)
        _page._end(asked)
    text = dump.read_text(encoding="utf-8")
    if "</html>" not in text:
        said = log.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        _without(f"{program} doesn't run here (exit code {asked.returncode}): {said}")
    found = re.search(r'<pre id="found">(.*?)</pre>', text, re.S)
    assert found, "the page didn't set its equations"
    return [dict(zip(EQUATIONS, one, strict=True)) for one in json.loads(html.unescape(found.group(1)))]


@pytest.fixture(scope="module")
def printed(tmp_path_factory):
    return _asked(tmp_path_factory.mktemp("print"), "?print", 1280)[0]


@pytest.fixture(scope="module")
def windows(tmp_path_factory):
    """In a window, then as it's made narrow and wide again"""
    return _asked(tmp_path_factory.mktemp("window"), "", 1280, (380, 1180))


@pytest.mark.parametrize("name", EQUATIONS)
def test_nothing_is_cut_off_on_paper(printed, name):
    assert printed[name]["past"] < 1
    assert printed[name]["same"], "a line lost something, or a mark"


def test_a_printed_page_is_as_wide_as_the_paper_whatever_the_window(printed):
    """So an equation is fitted to the panel it's printed in: 7.5 inches, at 96 pixels each"""
    assert printed["narrow"]["page"] == 720


def test_an_equation_that_fits_or_nearly_does_stays_on_its_line(printed):
    assert printed["narrow"]["size"] == 1 and not printed["narrow"]["lines"]
    assert 0.6 <= printed["a little wide"]["size"] < 1 and not printed["a little wide"]["lines"]


@pytest.mark.parametrize("name", [name for name in EQUATIONS if name not in ("narrow", "a little wide", "a matrix")])
def test_a_wide_equation_is_broken_and_can_be_read(printed, name):
    """Instead of being drawn small"""
    assert len(printed[name]["lines"]) > 1
    assert printed[name]["size"] >= 0.6


def test_each_step_starts_a_line(printed):
    first, second, *_, last = printed["steps in a row"]["lines"]
    assert first == "=f(a,b)" and second.startswith("=12.5") and last == "=42"


def test_a_sum_is_broken_before_its_signs(printed):
    first, *others = printed["a sum"]["lines"]
    assert first.startswith("=") and others and all(line.startswith("+") for line in others)


def test_a_product_is_broken_before_its_signs(printed):
    first, *others = printed["a product"]["lines"]
    assert others and all(line.startswith("\u22c5") for line in others)


def test_arguments_are_broken_after_their_commas(printed):
    *others, last = printed["arguments"]["lines"]
    assert others and all(line.endswith(",") for line in others) and not last.endswith(",")


def test_a_note_stays_whole(printed, windows):
    note = "(putting the constants in)"
    assert printed["a step and its note"]["lines"][-1].endswith(note)
    assert windows[1]["a step and its note"]["lines"][-1] == note  # there's no room for it beside the last term


def test_a_matrix_is_drawn_smaller_on_paper_and_scrolls_in_a_window(printed, windows):
    """It has no place to be broken"""
    assert not printed["a matrix"]["lines"] and printed["a matrix"]["size"] < 0.6
    assert windows[0]["a matrix"]["size"] == pytest.approx(0.6, abs=1e-3) and windows[0]["a matrix"]["past"] > 0


def test_lines_follow_the_windows_width(windows):
    wide, narrow, again = windows
    for name in set(EQUATIONS) - {"a matrix"}:
        assert narrow[name]["same"] and again[name]["same"]
        assert wide[name]["past"] < 1 and again[name]["past"] < 1
        assert again[name]["lines"] == wide[name]["lines"]
        assert again[name]["height"] == pytest.approx(wide[name]["height"], abs=1)
    assert len(narrow["a sum"]["lines"]) > len(wide["a sum"]["lines"])
