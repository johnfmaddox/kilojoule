"""
    export._pdf
    ~~~~~~~~~~~
    Shared helpers behind :func:`kilojoule.export.export_pdf`: turn a
    kilojoule notebook into a properly-typeset PDF via `nbconvert --to
    latex` + `xelatex`, working around problems in plain `jupyter
    nbconvert --to pdf`:

    1. Every ``\\cancel{...}`` term in kilojoule's energy/entropy-balance
       derivations throws ``! Undefined control sequence.`` -- nbconvert's
       default LaTeX template does not load the ``cancel`` package.
    2. Every ``Summary()`` state table (``QuantityTable.display()``, a
       pandas DataFrame rendered via ``display(HTML(...))``, so it only
       ever registers under the ``text/html`` mimetype) degrades into a
       flat list of numbers instead of a table -- ``text/html`` isn't
       even in nbconvert's LaTeX-exporter output-priority list, so it's
       invisible there and nbconvert falls back to the next
       representation available (``text/plain``) instead.
    3. A markdown cell's `<img src="attachment:NAME">` tag (a pasted image
       referenced as raw HTML rather than Markdown image syntax) vanishes
       from the PDF entirely -- pandoc drops raw HTML `<img>` tags as
       unsupported when converting to LaTeX, and even if it didn't,
       `\\includegraphics` can't load an `attachment:` URI as a file path
       anyway. See :func:`extract_cell_attachments`.
    4. A long equation runs off the edge of the page instead of wrapping --
       plain ``align`` only breaks where a literal ``\\\\`` says to. See
       :func:`convert_notebook_long_rows`.
    5. A Markdown list immediately following a paragraph, with no blank
       line between them, collapses into run-on text instead of becoming
       a proper list -- pandoc's markdown dialect requires that blank
       line. See :func:`ensure_blank_lines_before_lists`.
    6. A list hand-labeled ``(a)``, ``(b)``, ``(c)``, ... renders as a
       bullet list with a redundant literal "(a)" in the text, rather
       than a proper ``(a)``-labeled ``enumerate``. See
       :func:`convert_lettered_lists`.
    7. The PDF opens with nbconvert's generic title page. See
       :func:`remove_title_block`.
    8. A bare multi-subscript name such as ``eta_II_DL`` in math (usually
       an undefined variable echoed by a calculation display) aborts the
       whole compile with ``! Double subscript.``. See
       :func:`fix_double_subscripts`.
    9. A cell's footnotes would be listed at the end of its output, as in
       the notebook, not at the bottom of the page. See
       :func:`footnotes_to_latex`.
    10. A Markdown cell's ``[^name]`` prints as it's written when its note
        is in another cell. See :func:`share_footnotes`.
    11. A derivation longer than a page loses what's past the bottom. See
        :func:`allow_page_breaks`.

    Full details for each of the above are in
    :func:`~kilojoule.export.export_pdf`'s docstring, which this module's
    functions are called from.

    ``tools/pdf_export/export_notebook_to_pdf.py`` in the repository is a
    standalone command-line version of the same fixes. The two share no
    code on purpose: that script has no
    dependencies beyond the standard library, so it can execute a
    notebook from scratch with an arbitrary ``--kernel`` in a bare
    environment (e.g. CI), while this module is part of the installed
    ``kilojoule`` package -- importing it already pulls in every runtime
    dependency -- and is used by :func:`~kilojoule.export.export_pdf` on a
    notebook that's already running and already executed, so it has no
    execute or strip-CoCalc-only-cells step. When you change how tables or
    LaTeX are fixed in one, make the same change in the other;
    ``tests/test_pdf_export_sync.py`` compares them.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import warnings
from pathlib import Path

# Aliased -- this module's functions overwhelmingly use `html` as a
# parameter name for raw HTML text (matching export._ATTACHMENT_IMG_RE's
# convention), which would shadow a plain `import html`.
import html as _html_stdlib
from collections.abc import Container
from typing import Any

from . import sanitize_notebook_outputs

# Matches a *whole* `<img ...>` tag referencing `attachment:NAME`, unlike
# export._ATTACHMENT_IMG_RE (which matches only through the closing quote
# of `src="attachment:NAME"`, leaving any trailing attributes -- e.g.
# `style="max-width:100%"` -- as stray literal text after a substitution
# in extract_cell_attachments below; harmless for
# export.resolve_cell_attachments, which only rewrites the `src` value in
# place and leaves the rest of the tag as valid HTML, but not here, where
# the whole tag is replaced with Markdown image syntax).
_ATTACHMENT_IMG_TAG_RE = re.compile(
    r'<img\b[^>]*\bsrc=["\']attachment:([^"\']+)["\'][^>]*>', re.IGNORECASE
)

# Preference order when no engine is requested explicitly: xelatex and
# lualatex both support Unicode/system fonts natively (via `fontspec`),
# which matters for things like a bare "°" in a unit label; pdflatex is
# the most limited of the three (no `fontspec`) but is also the most
# commonly preinstalled, so it's kept as a last-resort fallback rather
# than left unsupported.
LATEX_ENGINES = ("xelatex", "lualatex", "pdflatex")

# ---------------------------------------------------------------------------
# Rewrite embedded HTML <table> blocks (in text/markdown or text/html
# outputs) as native LaTeX tabular blocks
# ---------------------------------------------------------------------------
TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
CAPTION_RE = re.compile(r"<caption\b[^>]*>(.*?)</caption>", re.DOTALL | re.IGNORECASE)
THEAD_RE = re.compile(r"<thead\b[^>]*>(.*?)</thead>", re.DOTALL | re.IGNORECASE)
TBODY_RE = re.compile(r"<tbody\b[^>]*>(.*?)</tbody>", re.DOTALL | re.IGNORECASE)
ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
CELL_RE = re.compile(r"<(th|td)\b[^>]*>(.*?)</\1>", re.DOTALL | re.IGNORECASE)

# Minimal LaTeX escaping for plain-text data cells. Headers are escaped only
# outside their $...$ symbol (see escape_latex_outside_math).
_LATEX_SPECIAL_RE = re.compile(r"([\\&%$#_{}~^])")
_LATEX_SPECIAL_MAP = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """Minimally LaTeX-escape plain-text table cell contents."""
    text = text.strip()
    if not text:
        return ""
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_MAP[m.group(1)], text)


_MATH_SPAN_RE = re.compile(r"(\$[^$]*\$)")


def escape_latex_outside_math(text: str) -> str:
    """LaTeX-escape `text` everywhere except its ``$...$`` math spans.

    For a table header like ``$h_{w}$ [kJ/kg_water]``: the symbol is
    already LaTeX, but the units come from pint as plain text, and a bare
    ``_`` there (humid-air units such as ``kg_water``) stops the compile
    with "Missing $ inserted".
    """
    text = _html_stdlib.unescape(text.strip())
    parts = _MATH_SPAN_RE.split(text)
    return "".join(
        part if i % 2 else _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_MAP[m.group(1)], part)
        for i, part in enumerate(parts)
    )


#: part of a table's entry with a style of its own: its uncertain digits, or its ±
#: (kilojoule.organization, the styles kilojoule.styles.css writes)
_STYLED_RE = re.compile(r'<span style="([^"<>]*)">((?:(?!</?span\b).)*)</span>', re.S)
#: a property of such a style: the LaTeX before and after what has it
_STYLED_LATEX = {
    "text-decoration: underline": (r"\underline{", "}"),
    "text-decoration: underline double": (r"\underline{\underline{", "}}"),
    "border: 1px solid": (r"{\setlength{\fboxsep}{1pt}\fbox{", "}}"),
    "font-weight: bold": (r"\textbf{", "}"),
    "font-size: 75%": (r"{\scriptsize ", "}"),
    "font-size: 60%": (r"{\tiny ", "}"),
}
_SUBSCRIPT_RE = re.compile(r"<sub>([^<]*)</sub>")


def _entry_text(text):
    """Text of a table's entry as LaTeX: a ± and what's written under
    it too"""
    text = "~".join(escape_latex(part) for part in text.split("\xa0"))
    return _SUBSCRIPT_RE.sub(r"\\textsubscript{\1}", text).replace("±", r"$\pm$")


def _entry_latex(text):
    """A table entry's text as LaTeX, with the parts that have a style"""
    from ..styles import for_latex

    parts = _STYLED_RE.split(text)  # text, style, styled, text, style, styled, ...
    done = _entry_text(parts[0])
    for style, styled, after in zip(parts[1::3], parts[2::3], parts[3::3]):
        styled = _entry_text(styled)
        color = None
        for each in filter(None, (p.strip() for p in style.split(";"))):
            name, _, value = (p.strip() for p in each.partition(":"))
            if name == "background-color":
                styled = f"{{\\setlength{{\\fboxsep}}{{1pt}}\\colorbox{{{value}}}{{{styled}}}}}"
            elif name == "color":
                color = value
            elif each in _STYLED_LATEX:
                before, end = _STYLED_LATEX[each]
                styled = f"{before}{styled}{end}"
        if color is not None and "background-color" not in style:
            styled = for_latex(f"{{\\color{{{color}}}{styled}}}")
        done += styled + _entry_text(after)
    return done


def captioned_block(*parts: str) -> str:
    """Join `parts` (each a line or multi-line string, in display order --
    e.g. a caption and the table/figure it captions, in whichever order
    the caller wants them to appear) inside a centered ``minipage`` the
    full ``\\linewidth`` wide.

    A ``minipage`` is typeset as a single, indivisible box: if it doesn't
    fit in the remaining space on the current page, LaTeX pushes the
    *whole* box to the next page rather than ever splitting a caption
    from the table/figure it's describing across a page break -- unlike
    plain ``\\begin{center}...\\end{center}``, which imposes no such
    constraint.

    Also a ``minipage`` is inline (horizontal-mode) content, like a large
    character -- it happily continues on the same line as whatever
    precedes it rather than starting on its own. This is invisible after
    ordinary paragraph text (already its own line), but a Markdown
    ``####``-level heading compiles to LaTeX's ``\\paragraph``, a
    deliberately *run-in* heading style that never inserts a line break
    before what follows it, regardless of blank lines in the source --
    unlike nbconvert's own plain (uncaptioned) image embedding, which
    happens to use a vertical-mode environment that forces one.
    ``\\leavevmode\\par`` restores that same forced break here: a bare
    ``\\par`` alone is not enough, since TeX treats ending an *empty*
    paragraph (no content typeset since the heading) as a no-op --
    ``\\leavevmode`` first guarantees there's something (a zero-width box)
    for it to actually end. Harmless when what precedes/follows is
    already its own paragraph.
    """
    body = "\n".join(parts)
    return (
        r"\leavevmode\par" + "\n"
        + r"\begin{minipage}{\linewidth}" + "\n"
        + r"\centering" + "\n"
        + body + "\n"
        + r"\end{minipage}" + "\n"
        + r"\leavevmode\par"
    )


# Fallback caption for a table saved before kilojoule.organization added
# a real <caption> tag to QuantityTable.display()'s own HTML (see
# default_table_caption there) -- kept in sync with that default so an
# already-existing notebook re-exported today reads the same either way.
_TABLE_CAPTION_FALLBACK = "State Properties"


def html_table_to_latex(html: str) -> str:
    """Convert one HTML ``<table>...</table>`` block to a LaTeX
    ``tabular``, wrapped in a conditional ``\\resizebox`` so wide
    kilojoule state tables shrink to fit ``\\linewidth`` instead of
    overflowing the page, centered on the page with an auto-numbered
    caption on top (via ``\\captionof{table}{...}`` from the `capt-of`
    package -- this isn't a floating ``table`` environment, so plain
    ``\\caption`` isn't available).

    The caption text is read from the table's own ``<caption>`` element
    if it has one (``QuantityTable.display()`` adds one, so the HTML and
    PDF exports of the same table always agree), falling back to
    :data:`_TABLE_CAPTION_FALLBACK` for a table saved before that existed.
    """
    caption_m = CAPTION_RE.search(html)
    caption = caption_m.group(1).strip() if caption_m else _TABLE_CAPTION_FALLBACK
    thead_m = THEAD_RE.search(html)
    tbody_m = TBODY_RE.search(html)

    header_cells = []
    if thead_m:
        rows = ROW_RE.findall(thead_m.group(1))
        if rows:
            # Use the last header row (pandas sometimes emits a blank first
            # <th> for the index column, rendered here as an empty leading
            # column).
            header_cells = [c[1].strip() for c in CELL_RE.findall(rows[-1])]

    body_rows = []
    if tbody_m:
        for row_html in ROW_RE.findall(tbody_m.group(1)):
            cells = [c[1].strip() for c in CELL_RE.findall(row_html)]
            body_rows.append(cells)

    ncols = len(header_cells) if header_cells else (len(body_rows[0]) if body_rows else 0)
    if ncols == 0:
        return html  # nothing recognizable -- leave the original HTML alone

    colspec = "l" + "r" * (ncols - 1)
    lines = [r"\begin{tabular}{%s}" % colspec, r"\toprule"]

    if header_cells:
        padded = [escape_latex_outside_math(c) for c in header_cells]
        padded += [""] * (ncols - len(header_cells))
        lines.append(" & ".join(padded) + r" \\")
        lines.append(r"\midrule")

    for row in body_rows:
        row = row + [""] * (ncols - len(row))
        escaped = [c if c in ("", "-") else _entry_latex(c) for c in row]
        if row[0]:
            # a row's label may be math: a process, $1 \to 2$
            escaped[0] = escape_latex_outside_math(row[0])
        lines.append(" & ".join(escaped) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    table_tex = "\n".join(lines)

    resized = (
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"
        + "\n" + table_tex + "\n"
        + r"}"
    )
    return captioned_block(
        r"\captionof{table}{%s}" % escape_latex(_html_stdlib.unescape(caption)),
        resized,
    )


# ---------------------------------------------------------------------------
# Convert kilojoule.plotting.PropertyPlot.show()'s captioned
# <figure><img src="data:...">...<figcaption>...</figcaption></figure>
# into a centered, captioned LaTeX \includegraphics
# ---------------------------------------------------------------------------
FIGURE_RE = re.compile(r"<figure\b[^>]*>(.*?)</figure>", re.DOTALL | re.IGNORECASE)
FIGCAPTION_RE = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.DOTALL | re.IGNORECASE)
DATA_URI_IMG_RE = re.compile(
    r'<img\b[^>]*\bsrc="data:([^;"]+);base64,([^"]+)"[^>]*>', re.IGNORECASE
)


def html_figure_to_latex(html: str, out_path: str | Path) -> tuple[str, Path | None]:
    """Convert one ``<figure><img src="data:MIME;base64,...">...
    <figcaption>...</figcaption></figure>`` block -- as
    :meth:`kilojoule.plotting.PropertyPlot.show` displays a captioned plot
    -- to a centered LaTeX ``\\includegraphics`` with the caption below it
    (``\\captionof{figure}{...}`` from the `capt-of` package -- this isn't
    a floating ``figure`` environment, so plain ``\\caption`` isn't
    available), extracting the embedded image to a real file.

    :param html: raw HTML text containing (at least) one ``<figure>`` block
    :param out_path: file path to write the extracted image to (its
        suffix is corrected to match the image's real mimetype if needed)
    :returns: `(new_text, out_path)` with the figure replaced and the
        image written, using `out_path`'s corrected suffix -- or
        `(html, None)` unchanged if nothing recognizable was found (no
        `<figure>`, or none containing a `data:` URI `<img>`)
    """
    fig_m = FIGURE_RE.search(html)
    if not fig_m:
        return html, None
    body = fig_m.group(1)
    img_m = DATA_URI_IMG_RE.search(body)
    if not img_m:
        return html, None

    mimetype, b64data = img_m.group(1), img_m.group(2)
    ext = mimetype.rsplit("/", 1)[-1]
    if out_path.suffix.lower().lstrip(".") != ext.lower():
        out_path = out_path.with_name(out_path.name + f".{ext}")
    out_path.write_bytes(base64.b64decode(b64data))

    cap_m = FIGCAPTION_RE.search(body)
    caption = escape_latex(_html_stdlib.unescape(cap_m.group(1)).strip()) if cap_m else None

    parts = [r"\includegraphics[width=0.8\linewidth]{%s}" % out_path.name]
    if caption:
        parts.append(r"\captionof{figure}{%s}" % caption)

    new_text = html[:fig_m.start()] + captioned_block(*parts) + html[fig_m.end():]
    return new_text, out_path


def extract_cell_figures(nb: dict[str, Any], stem: str) -> tuple[int, list[Path]]:
    """Apply :func:`html_figure_to_latex` to every ``<figure>`` block in a
    code cell's output, under ``text/html`` (see
    :func:`fix_notebook_tables` for why that mimetype needs special
    handling for nbconvert's LaTeX exporter) or ``text/markdown`` (a
    ``%%kilojoule`` cell's output, which holds the optimizer's
    ``#[plot]``), landing the fixed LaTeX in ``text/markdown`` (creating
    it if absent) and writing each extracted image to a file next to the
    notebook (mutates `nb` in place).

    :param nb: parsed notebook dict (mutated in place)
    :param stem: base filename (no extension) extracted image files are
        prefixed with, so they sit alongside -- and are identifiable as
        belonging to -- the notebook being converted
    :returns: `(n_fixed, [Path, ...])` -- count of figures converted, and
        the files written (for the caller to clean up)
    """
    written = []
    n_fixed = 0
    for ci, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        for oi, output in enumerate(cell.get("outputs", []) or []):
            data = output.get("data")
            if not data:
                continue
            for key in ("text/markdown", "text/html"):
                src = data.get(key)
                if src is not None and "<figure" in ("".join(src) if isinstance(src, list) else src):
                    break
            else:
                continue
            was_list = isinstance(src, list)
            fixed = "".join(src) if was_list else src
            found = 0
            while True:
                suffix = "" if found == 0 else f"-{found + 1}"
                out_path = Path(f"{stem}.pdf-export-figure-cell{ci}-output{oi}{suffix}")
                fixed, written_path = html_figure_to_latex(fixed, out_path)
                if written_path is None:
                    break
                written.append(written_path)
                found += 1
            if not found:
                continue
            n_fixed += found
            data["text/markdown"] = fixed.splitlines(keepends=True) if was_list else fixed
    return n_fixed, written


def fix_markdown_tables(text: str) -> str:
    # Surround the replacement with blank lines so it becomes its own
    # Markdown paragraph/block rather than continuing inline after the
    # preceding text. Without this, pandoc treats "descriptive text\n<table>"
    # as a single paragraph whose first line is not the paragraph's last
    # line, so LaTeX's full-justification stretches the short text line's
    # interword spacing to fill the line -- a distinctive too-wide-gaps
    # artifact right before every table.
    return TABLE_RE.sub(lambda m: "\n\n" + html_table_to_latex(m.group(0)) + "\n\n", text)


def extract_cell_attachments(nb: dict[str, Any], stem: str) -> tuple[int, list[Path]]:
    """Extract each markdown cell's `<img src="attachment:NAME">`-referenced
    image (already embedded as base64 in that cell's `attachments` dict,
    per the nbformat spec) to a real file next to the notebook, and rewrite
    that tag to reference the file instead (mutates `nb` in place): plain
    Markdown image syntax normally, or -- when the ``<img>`` is wrapped in
    a ``<figure>...<figcaption>...</figcaption>...</figure>`` (the same
    convention :meth:`kilojoule.plotting.PropertyPlot.show` uses) -- a
    centered, captioned LaTeX ``\\includegraphics`` instead (see
    :func:`html_figure_to_latex`, which this mirrors).

    pandoc -- which nbconvert's LaTeX exporter uses to turn markdown into
    LaTeX -- drops a raw HTML `<img>`/`<figure>` tag as unsupported raw
    HTML when the target is LaTeX, regardless of its `src`; an
    `attachment:` URI isn't something `\\includegraphics` could load as a
    file path either way. Rewriting to a real file lets pandoc (or, for a
    captioned figure, this function directly) turn it into a proper
    `\\includegraphics`, the same as any other embedded plot.

    :param nb: parsed notebook dict (mutated in place)
    :param stem: base filename (no extension) the extracted image files
        are prefixed with, so they sit alongside -- and are identifiable
        as belonging to -- the notebook being converted
    :returns: `(n_fixed, [Path, ...])` -- count of tags rewritten, and the
        files written (for the caller to clean up)
    """
    written = []
    n_fixed = 0
    for ci, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        attachments = cell.get("attachments")
        if not attachments:
            continue
        source = cell.get("source", "")
        was_list = isinstance(source, list)
        original_text = "".join(source) if was_list else source
        if "attachment:" not in original_text:
            continue

        def _write_attachment(name):
            """Decode and write attachment `name` to a file next to the
            notebook; `None` if there's no attachment by that name."""
            att = attachments.get(name)
            if not att:
                return None
            mimetype, att_data = next(iter(att.items()))
            if isinstance(att_data, list):
                att_data = "".join(att_data)
            ext = mimetype.rsplit("/", 1)[-1]
            file_path = Path(f"{stem}.pdf-export-attachment-cell{ci}-{name}")
            if file_path.suffix.lower().lstrip(".") != ext.lower():
                file_path = file_path.with_name(file_path.name + f".{ext}")
            file_path.write_bytes(base64.b64decode(att_data))
            return file_path

        def _replace_figure(m):
            nonlocal n_fixed
            body = m.group(1)
            img_m = _ATTACHMENT_IMG_TAG_RE.search(body)
            if not img_m:
                return m.group(0)  # no attachment <img> in here -- leave alone
            file_path = _write_attachment(img_m.group(1))
            if file_path is None:
                return m.group(0)
            written.append(file_path)
            n_fixed += 1
            cap_m = FIGCAPTION_RE.search(body)
            caption = (
                escape_latex(_html_stdlib.unescape(cap_m.group(1)).strip())
                if cap_m else None
            )
            parts = [r"\includegraphics[width=0.8\linewidth]{%s}" % file_path.name]
            if caption:
                parts.append(r"\captionof{figure}{%s}" % caption)
            return captioned_block(*parts)

        def _replace_bare_img(m):
            nonlocal n_fixed
            file_path = _write_attachment(m.group(1))
            if file_path is None:
                return m.group(0)  # no matching attachment -- leave as-is
            written.append(file_path)
            n_fixed += 1
            return f"![]({file_path.name})"

        # Collapse any <figure>...<img src="attachment:...">...
        # <figcaption>...</figcaption>...</figure> wrapper into a
        # captioned embed first, then handle any remaining bare
        # <img src="attachment:...">.
        text = FIGURE_RE.sub(_replace_figure, original_text)
        text = _ATTACHMENT_IMG_TAG_RE.sub(_replace_bare_img, text)
        if text != original_text:
            cell["source"] = text.splitlines(keepends=True) if was_list else text
    return n_fixed, written


# ---------------------------------------------------------------------------
# Long-equation wrapping: split a too-wide `align` row at `=` step
# boundaries and/or `+`/`-` term boundaries, using real measured widths
# (see measure_latex_widths) to decide where a break actually fits, rather
# than a character- or term-count proxy for line width.
# ---------------------------------------------------------------------------
_ALIGN_ENV_RE = re.compile(r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}", re.DOTALL)
_LONG_ROWS_RE = re.compile(r"\\begin\{(?:align|gather)\*?\}")
#: Equations centered one by one, as a solution's steps are, and what lines up
#: the ones that go on from one another
_GATHER_ENV_RE = re.compile(r"\\begin\{(gather\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_ALIGNED_ENV_RE = re.compile(r"\\begin\{aligned\}(.*)\\end\{aligned\}", re.DOTALL)

# Code-cell outputs that can hold an `align` block: `%%kilojoule` displays
# Markdown, `Summary`/`Quantities` display LaTeX.
_ALIGN_OUTPUT_MIMETYPES = ("text/markdown", "text/latex")


def _command_at(s, command, i):
    """Whether the LaTeX command `command` is at index `i` of `s`: ``\\right``
    is in ``\\right)``, but not in ``\\rightarrow``."""
    end = i + len(command)
    return s.startswith(command, i) and not s[end:end + 1].isalpha()


def _group_end(s, start):
    """The index after the ``}`` that closes the ``{`` at `start` of `s`, or
    the length of `s` if nothing does"""
    depth = 0
    i = start
    while 0 <= i < len(s):
        if s[i] == "\\":
            i += 2  # \{ and \} don't open or close a group
            continue
        depth += (s[i] == "{") - (s[i] == "}")
        i += 1
        if depth == 0:
            return i
    return len(s)


def _top_level_equals_positions(s):
    """Indices of every ``=`` in `s` that sits outside any ``{...}`` *or*
    ``\\left...\\right`` nesting (i.e. is a real top-level relation, not
    e.g. inside a `\\frac{...}{...}` argument or a `\\left(...\\right)`
    group -- splitting a row in the middle of either leaves an unmatched
    delimiter behind, a LaTeX error)."""
    depth = 0
    positions = []
    i = 0
    n = len(s)
    while i < n:
        if _command_at(s, "\\left", i):
            depth += 1
            i += len("\\left")
            continue
        if _command_at(s, "\\right", i):
            depth -= 1
            i += len("\\right")
            continue
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "=" and depth == 0:
            positions.append(i)
        i += 1
    return positions


def _alignment_tab_positions(s):
    """Indices of the ``&`` column separators in `s` that belong to the
    enclosing ``align`` row itself -- not an escaped ``\\&``, and not one
    inside a ``{...}`` group or a nested ``\\begin...\\end`` environment
    (e.g. a ``bmatrix``)."""
    depth = 0
    positions = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("\\begin{", i):
            depth += 1
            i += len("\\begin")
            continue
        if s.startswith("\\end{", i):
            depth -= 1
            i += len("\\end")
            continue
        c = s[i]
        if c == "\\" and i + 1 < n and not s[i + 1].isalpha():
            i += 2  # control symbol: \&, \{, \}, \\, \, ...
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "&" and depth == 0:
            positions.append(i)
        i += 1
    return positions


def _alignment_tab_count(s):
    """Number of ``&`` column separators in `s` (see
    :func:`_alignment_tab_positions`)."""
    return len(_alignment_tab_positions(s))


def _alignment_cells(row):
    """`row` split at its own ``&`` column separators (see
    :func:`_alignment_tab_positions`), so ``"&".join(cells) == row``."""
    cells = []
    start = 0
    for pos in _alignment_tab_positions(row):
        cells.append(row[start:pos])
        start = pos + 1
    cells.append(row[start:])
    return cells


# what ends a row: \\, \\* or \\[8pt] (the space asked for after it)
_ROW_END_RE = re.compile(r"\\\\\*?(?:\[[^\[\]]*\])?")
# what leaves a row without a number
_NOTAG_RE = re.compile(r"[ \t]*\\(?:notag|nonumber)(?![A-Za-z])[ \t]*")
# and what says which number it has: \label, or \tag (\tag{\ref{eq:x}} for an equation shown again)
_LABEL_RE = re.compile(r"[ \t]*(\\(?:label|tag\*?)\{(?:[^{}]|\{[^{}]*\})*\})")


def _split_rows(body: str) -> tuple[list[str], list[str]]:
    """The rows of an ``align`` block's `body`, and what ends each: ``\\\\``,
    or ``\\\\[8pt]`` or ``\\\\*`` as written. Blank rows are left out."""
    rows, ends, start = [], [], 0
    for m in _ROW_END_RE.finditer(body):
        rows.append(body[start:m.start()])
        ends.append(m.group(0))
        start = m.end()
    rows.append(body[start:])
    ends.append("\\\\")
    kept = [(row, end) for row, end in zip(rows, ends) if row.strip()]
    return [row for row, _ in kept], [end for _, end in kept]


def _split_numbers(rows: list[str]) -> tuple[list[str], list[str | None]]:
    """`rows` without what they say of their numbers, and what each says:
    its ``\\label`` or ``\\tag``, ``""`` for one numbered with neither, and
    ``None`` for one with a ``\\notag``"""
    numbers = [None if _NOTAG_RE.search(row) else " ".join(_LABEL_RE.findall(row)) for row in rows]
    return [_LABEL_RE.sub("", _NOTAG_RE.sub("", row)) for row in rows], numbers


def _one_number(pieces: list[str], number: str | None, env: str) -> list[str]:
    """The `pieces` one row was split into, with its `number`, as
    :func:`_split_numbers` gives it, on the first: it's still one line of
    the notebook"""
    none = "" if env == "align*" else "\\notag"

    def marked(piece, mark):
        comment = re.search(r"(?<!\\)%", piece)  # one the row was written with
        at = comment.start() if comment else len(piece)
        return f"{piece[:at].rstrip()} {mark} {piece[at:]}".strip() if mark else piece

    return [marked(piece, none if index or number is None else number) for index, piece in enumerate(pieces)]


def _joined_rows(rows: list[str], ends: list[str]) -> str:
    """`rows` as an ``align`` block's body, each but the last with its end"""
    return "  " + "".join(f"{row} {end}\n  " for row, end in zip(rows[:-1], ends)) + rows[-1]


def _is_multicolumn_row(row):
    """True for an ``align`` row laid out as several side-by-side
    ``symbol &= value`` columns (e.g. :class:`~kilojoule.display.Quantities`
    with ``n_col > 1``, or a hand-written ``a &= 1 & b &= 2`` row) rather
    than one equation. Its extra ``=`` signs are separate equations, not
    steps of one progression, so it's never split at ``=`` or ``+``/``-``;
    a too-wide one is instead wrapped between its column pairs (see
    :func:`wrap_multicolumn_block`)."""
    return _alignment_tab_count(row) > 1


def _pair_count(row):
    """Number of ``lhs & rhs`` column pairs in one ``align`` row."""
    return (_alignment_tab_count(row) + 2) // 2


def _is_blank_cell(cell):
    """True for an empty ``align`` cell, e.g. the ``{  }`` that
    :class:`~kilojoule.display.Quantities` leaves after a short last row."""
    return not cell.replace("{", "").replace("}", "").strip()


def _grid_rows(raw_rows, cols):
    """`raw_rows` rewrapped to at most `cols` column pairs per row,
    breaking only at the ``&`` between one pair and the next (never at an
    ``=`` inside a pair), and keeping every original row break -- so
    entries from different rows are never merged onto one line. Blank
    trailing cells are dropped, so they can't become an empty row."""
    out = []
    for raw_row in raw_rows:
        cells = _alignment_cells(raw_row.strip())
        pairs = [cells[i:i + 2] for i in range(0, len(cells), 2)]
        while len(pairs) > 1 and all(_is_blank_cell(c) for c in pairs[-1]):
            pairs.pop()
        for start in range(0, len(pairs), cols):
            chunk = pairs[start:start + cols]
            out.append("&".join(cell for pair in chunk for cell in pair).strip())
    return out


def _grid_candidates(raw_rows):
    """Every layout :func:`wrap_multicolumn_block` considers for a
    multi-column block, widest first: ``[(cols, rows), ...]`` for `cols`
    from the block's widest row's pair count down to 1 -- the first one
    being the block exactly as written."""
    max_pairs = max(_pair_count(r) for r in raw_rows)
    return [(cols, _grid_rows(raw_rows, cols)) for cols in range(max_pairs, 0, -1)]


def _aligned_snippet(rows):
    """A layout's rows as one ``aligned`` environment -- the snippet
    :func:`measure_latex_widths` measures for it. ``aligned`` sets its
    columns exactly like ``align`` does, with ``\\minalignsep`` (the
    minimum ``align`` ever uses) between column pairs, so its width is the
    narrowest the real ``align`` block can be."""
    return "\\begin{aligned}" + " \\\\ ".join(rows) + "\\end{aligned}"


def _is_multicolumn_block(raw_rows):
    """True if any row of an ``align`` block is multi-column (see
    :func:`_is_multicolumn_row`) -- its columns are shared by every row,
    so the whole block is wrapped as one grid."""
    return any(_is_multicolumn_row(r) for r in raw_rows)


def wrap_multicolumn_block(raw_rows: list[str], widths: dict[str, float], row_width: float,
                           numbered: bool = True) -> list[str]:
    """Wrap a multi-column ``align`` block (see :func:`_is_multicolumn_row`)
    that's too wide for the page by moving whole ``symbol = value`` column
    pairs onto the next row -- never breaking an equation at its ``=``.
    Uses the most pairs per row whose real measured width (see
    :func:`_aligned_snippet`) fits, the same for every row so the columns
    stay aligned, and keeps every original row break.

    Leaves the rows as written if they already fit or a width wasn't
    measured; falls back to one pair per row if even that is too wide.

    :param raw_rows: the block's ``\\\\``-split rows
    :param widths: `{snippet: width_pt}`, from :func:`measure_latex_widths`
    :param row_width: usable page width, in points, from
        :func:`measure_latex_widths`
    :param numbered: leave room for an equation number on each row --
        ``align``, not ``align*`` (Default value = True)
    :returns: the block's rows after wrapping
    """
    candidates = _grid_candidates(raw_rows)
    if row_width is None:
        return candidates[0][1]
    safe_width = row_width - _WIDTH_SAFETY_MARGIN_PT
    if numbered:
        safe_width -= _TAG_RESERVE_PT
    for _, rows in candidates:
        width = widths.get(_aligned_snippet(rows))
        if width is None:
            return candidates[0][1]  # can't tell -- leave it as written
        if width <= safe_width:
            return rows
    return candidates[-1][1]


#: the note at the end of a row, "(from the general solution)", which can have
#: math in it: "(boundary condition at x = L: convection, line 6)"
_ROW_NOTE_RE = re.compile(r"\\qquad\s*\\text\{\((?:(?!\\qquad).)*\)\}\s*(?:\\(?:label|tag)\{[^{}]*\}\s*)*$", re.S)


def _note_start(row):
    """Where the note at the end of `row` begins, or the row's length if it
    has none. A note stays whole: its "=" and "+" aren't the formula's."""
    note = _ROW_NOTE_RE.search(row)
    return note.start() if note else len(row)


def split_progression_row(row: str) -> list[str]:
    """Split one ``align`` row at each top-level ``=`` beyond the first
    into multiple ``&=``-prefixed rows -- turning a single-line
    symbolic-=-substituted-=-numeric progression (kilojoule's usual
    single-row format) into one row per step, exactly the same way
    kilojoule's own multi-step derivations are already written by hand.
    Only ever splits at a step boundary, so it can't cut off midway
    through a fraction or other braced group. A multi-column row (see
    :func:`_is_multicolumn_row`) is left as is.

    :returns: a list of row fragments (a 1-element list, i.e. `[row]`
        unchanged, if there's nothing to split -- 0 or 1 top-level `=`,
        or a multi-column row)
    """
    stripped = row.strip()
    if _is_multicolumn_row(stripped):
        return [stripped]
    note = _note_start(stripped)
    positions = [at for at in _top_level_equals_positions(stripped) if at < note]
    if len(positions) <= 1:
        return [stripped]
    segments = []
    start = 0
    for pos in positions[1:]:
        segments.append(stripped[start:pos].strip())
        start = pos
    segments.append(stripped[start:].strip())
    return [segments[0]] + ["&" + seg for seg in segments[1:]]




def _top_level_term_positions(s):
    """Indices of every top-level *binary* ``+``/``-`` in `s` -- i.e. one
    separating two terms, not a unary sign on a signed number (as in
    ``\\cdot -52.547``) -- outside any ``{...}``/``\\left...\\right``
    nesting. A ``+``/``-`` counts as binary if the last significant token
    before it is something that can end a term (a digit, letter, ``}``, or
    closed ``\\right...``); anything else (start of string, another
    operator, an open ``(``/``{``) makes it a leading/unary sign instead.
    """
    depth = 0
    positions = []
    prev_ends_operand = False
    i = 0
    n = len(s)
    while i < n:
        if _command_at(s, "\\left", i):
            depth += 1
            prev_ends_operand = False
            i += len("\\left")
            # consume the delimiter itself (e.g. "(", "[", "\{") so it
            # isn't also processed by the generic branches below, which
            # would (harmlessly, but redundantly) re-decide operand state
            i += 2 if s.startswith("\\", i) else 1 if i < n else 0
            continue
        if _command_at(s, "\\right", i):
            depth -= 1
            i += len("\\right")
            # consume the delimiter itself (e.g. ")", "]", "\}") as part
            # of this token -- crucially, *before* setting
            # prev_ends_operand, since otherwise the delimiter character
            # would fall through to the generic branches below and reset
            # it back to False, making the binary "-"/"+" that actually
            # follows a "\right)" (very common: "...\right) - {m}_1...")
            # look like a unary sign and get skipped as a split point.
            i += 2 if s.startswith("\\", i) else 1 if i < n else 0
            prev_ends_operand = True
            continue
        if _command_at(s, "\\begin", i) or _command_at(s, "\\end", i):
            # a matrix is one operand: the signs of its values split nothing
            begins = _command_at(s, "\\begin", i)
            depth += 1 if begins else -1
            i = _group_end(s, s.find("{", i))
            prev_ends_operand = not begins
            continue
        if _command_at(s, "\\cdot", i):
            prev_ends_operand = False
            i += len("\\cdot")
            continue
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == "{":
            depth += 1
            prev_ends_operand = False
        elif c == "}":
            depth -= 1
            prev_ends_operand = True
        elif c in "+-" and depth == 0:
            if prev_ends_operand:
                positions.append(i)
            prev_ends_operand = False
        elif c == "\\":
            # any other command (\mathrm, \frac, ...) -- not itself an
            # operand end; let its own braces/content decide that
            prev_ends_operand = False
        elif c.isalnum() or c in ".":
            prev_ends_operand = True
        else:
            prev_ends_operand = False
        i += 1
    return positions


def _split_at_positions(s, positions):
    """Split `s` into fragments starting at each index in `positions`
    (each fragment keeps its own leading character(s), so
    ``"".join(fragments) == s``); `[s]` unchanged if `positions` is empty."""
    if not positions:
        return [s]
    fragments = []
    start = 0
    for pos in positions:
        fragments.append(s[start:pos])
        start = pos
    fragments.append(s[start:])
    return fragments


def _top_level_positions(s, token):
    """Indices of every `token` in `s`, a command or a character, outside any
    ``{...}``, ``\\left...\\right`` or matrix"""
    depth = 0
    positions = []
    i = 0
    n = len(s)
    while i < n:
        if _command_at(s, "\\left", i):
            depth += 1
            i += len("\\left")
            i += 2 if s.startswith("\\", i) else 1 if i < n else 0
            continue
        if _command_at(s, "\\right", i):
            depth -= 1
            i += len("\\right")
            i += 2 if s.startswith("\\", i) else 1 if i < n else 0
            continue
        if _command_at(s, "\\begin", i) or _command_at(s, "\\end", i):
            depth += 1 if _command_at(s, "\\begin", i) else -1
            i = _group_end(s, s.find("{", i))
            continue
        if _command_at(s, token, i) if token.startswith("\\") else s[i] == token:
            if depth == 0:
                positions.append(i)
            i += len(token)
            continue
        c = s[i]
        if c == "\\" and not s[i + 1:i + 2].isalpha():
            i += 2  # control symbol: \, isn't a comma, nor \{ a group
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    return positions


def _top_level_cdot_positions(s):
    """Indices of every top-level ``\\cdot`` in `s` (outside any
    ``{...}``/``\\left...\\right`` nesting) -- the fallback split point
    for a term with no top-level ``+``/``-`` of its own (e.g. a single,
    very wide product chain like ``a \\cdot (\\text{...}) \\cdot b``)."""
    return _top_level_positions(s, "\\cdot")


def _right_side(row):
    """Where the right side of `row` begins: after its ``&``, or at 0 if it
    has none. A row is only split there: a left side goes on in its own
    column, and a second ``&`` would start another one."""
    tabs = _alignment_tab_positions(row)
    return tabs[0] + 1 if tabs else 0


def _row_terms(row):
    """Split one row into the top-level +/- terms of its right side (see
    :func:`_top_level_term_positions`), with its left side in the first and
    its note, if it has one, as the last (see :func:`_note_start`); each
    fragment keeps its own leading operator/spacing, so
    ``"".join(terms) == row``.

    :returns: a 1-element list, `[row]`, if there's nothing to split at
    """
    first, note = _right_side(row), _note_start(row)
    positions = [at for at in _top_level_term_positions(row) if first < at < note]
    return _split_at_positions(row, positions + [note] if 0 < note < len(row) else positions)


def _factors(term):
    """A term split at the top-level ``\\cdot``s of its right side; a note
    stays whole"""
    if not _note_start(term):
        return [term]
    first = _right_side(term)
    return _split_at_positions(term, [at for at in _top_level_cdot_positions(term) if at >= first])


_FRACTION_RE = re.compile(r"\\d?frac\s*(?=\{)")

#: what a bracket is, after \left or \right: ``(``, ``\{``, ``\langle``
_DELIMITER_RE = re.compile(r"\s*(?:\\(?:[A-Za-z]+|.)|.)", re.S)

#: A fraction or a pair of brackets with less LaTeX than this is never as wide
#: as a page, so what's in it isn't measured: most are units,
#: ``\frac{\mathrm{W}}{\mathrm{m}}``.
_SHORT_GROUP = 60

#: How TeX sets both sides of a fraction in a displayed equation: smaller than
#: a row of its own, for the fractions in them
_TEXT_STYLE = "\\textstyle "


def _right_of(s, start):
    """The index of the ``\\right`` that goes with the ``\\left`` before
    `start`, or the length of `s` if none does"""
    depth = 1
    for i in range(start, len(s)):
        depth += _command_at(s, "\\left", i) - _command_at(s, "\\right", i)
        if depth == 0:
            return i
    return len(s)


def _nested(s):
    """The fractions and the pairs of brackets in `s` that aren't inside
    another: ``(start, end, spans)``, with ``s[start:end]`` the whole of it
    and `spans` where what's inside it begins and ends, two of them for a
    fraction and one for brackets. None in an exponent, a subscript or a
    matrix, which are set too small or too close to go on over lines."""
    found = []
    matrices = 0
    i = 0
    while i < len(s):
        fraction = None if matrices else _FRACTION_RE.match(s, i)
        if fraction:
            top_end = _group_end(s, fraction.end())
            bottom = top_end + len(s[top_end:]) - len(s[top_end:].lstrip())
            if s[bottom:bottom + 1] == "{":
                end = _group_end(s, bottom)
                found.append((i, end, [(fraction.end() + 1, top_end - 1), (bottom + 1, end - 1)]))
                i = end
            else:
                i = top_end
        elif _command_at(s, "\\left", i) and not matrices:
            inside = _DELIMITER_RE.match(s, i + len("\\left"))
            right = _right_of(s, i + len("\\left"))
            closing = _DELIMITER_RE.match(s, right + len("\\right"))
            if inside and closing:
                found.append((i, closing.end(), [(inside.end(), right)]))
                i = closing.end()
            else:
                i += len("\\left")
        elif _command_at(s, "\\begin", i):
            matrices += 1
            i += len("\\begin")
        elif _command_at(s, "\\end", i):
            matrices -= 1
            i += len("\\end")
        elif s[i] in "^_":
            script = i + 1 + len(s[i + 1:]) - len(s[i + 1:].lstrip())
            i = _group_end(s, script) if s[script:script + 1] == "{" else i + 1
        else:
            i += 2 if s[i] == "\\" else 1
    return found


def _bracket_terms(s):
    """What's in a pair of brackets, `s`, in pieces: the items of a list,
    each with its comma, or else the terms of a sum"""
    items = _split_at_positions(s, [at + 1 for at in _top_level_positions(s, ",") if s[at + 1:].strip()])
    return items if len(items) > 1 else _row_terms(s)


def _is_list(pieces):
    """Whether `pieces` are the items of a list: each but the last ends with a comma"""
    return len(pieces) > 1 and all(piece.rstrip().endswith(",") for piece in pieces[:-1])


def _row_lhs(row):
    """The left side of an ``align`` row, before its first ``&``, or ``""``
    if it has no ``&`` or nothing before it. The widest one in a block
    sets the width of its left column, which every row has."""
    lhs, sep, _ = row.partition("&")
    return lhs.strip() if sep else ""


def _iter_equation_texts(nb):
    """Yield every text in `nb` that can have equations in it: every
    markdown cell's source and every code cell's ``text/markdown`` or
    ``text/latex`` output."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            texts = [cell.get("source", "")]
        elif cell.get("cell_type") == "code":
            texts = [
                out["data"][key]
                for out in (cell.get("outputs", []) or [])
                for key in _ALIGN_OUTPUT_MIMETYPES
                if out.get("data", {}).get(key) is not None
            ]
        else:
            continue
        for source in texts:
            yield "".join(source) if isinstance(source, list) else source


def _iter_align_blocks(nb):
    """Yield the ``\\\\``-split rows of every ``align`` block in `nb` (before
    :func:`split_progression_row`), and those that a line of a ``gather``
    block has when it's too wide (see :func:`_gather_line_rows`)."""
    for text in _iter_equation_texts(nb):
        for m in _ALIGN_ENV_RE.finditer(text):
            raw_rows, _ = _split_numbers(_split_rows(m.group(1))[0])
            if raw_rows:
                yield raw_rows
        for line in _gather_lines(text):
            yield _gather_line_rows(line)[0]


def _gather_line_spans(body):
    """Where each line of a ``gather`` block's `body` is, as ``(start,
    end)``: a ``\\\\`` in an environment inside it doesn't end one"""
    spans, start, depth = [], 0, 0
    for m in re.finditer(r"\\(begin|end)\{|\\\\\*?(?:\[[^\[\]]*\])?", body):
        if m.group(1):
            depth += 1 if m.group(1) == "begin" else -1
        elif depth == 0:
            spans.append((start, m.start()))
            start = m.end()
    return spans + [(start, len(body))]


def _gather_line(text):
    """A line of a ``gather`` block without the space around it and its
    ``\\notag``, or ``None`` if it can't be broken: it has a tag or a label,
    or an environment that isn't one ``aligned`` around all of it"""
    line = _NOTAG_RE.sub("", text).strip()
    inside = _ALIGNED_ENV_RE.fullmatch(line)
    if not line or re.search(r"\\(?:tag|label)\b", line) or "\\begin{" in (inside.group(1) if inside else line):
        return None
    return line


def _gather_lines(text):
    """Every line of the ``gather`` blocks in `text` that can be broken"""
    for m in _GATHER_ENV_RE.finditer(text):
        for start, end in _gather_line_spans(m.group(2)):
            line = _gather_line(m.group(2)[start:end])
            if line is not None:
                yield line


def _gather_line_rows(line):
    """A line of a ``gather`` block as the rows of an ``align``, and what
    ends each: those of its ``aligned``, or itself with an ``&`` before its
    first ``=``"""
    inside = _ALIGNED_ENV_RE.fullmatch(line)
    if inside:
        return _split_rows(inside.group(1))
    positions = _top_level_equals_positions(line[:_note_start(line)])
    return [f"{line[:positions[0]]}&{line[positions[0]:]}" if positions else line], ["\\\\"]


# math in a line of text, $...$, with brackets that LaTeX sizes
_INLINE_BRACKETS_RE = re.compile(r"(?<![\\$])\$(?!\$)((?:\\.|[^$\\\n])*?\\left(?![A-Za-z])(?:\\.|[^$\\\n])*)\$(?!\$)")


def _open_inline_brackets(text, widths, row_width):
    """`text` with the brackets of each formula in it that's wider than a
    line at a fixed size, and how many were changed: LaTeX starts a new line
    at a sign in a formula, but never between ``\\left`` and ``\\right``."""
    count = 0

    def replace(m):
        nonlocal count
        math = m.group(1)
        if row_width is None or widths.get(_TEXT_STYLE + math.strip(), 0.0) <= row_width:
            return m.group(0)
        for start, end, spans in reversed(_nested(math)):
            if len(spans) == 1 and end - start >= _SHORT_GROUP and "\\middle" not in math[start:end]:
                right = spans[0][1]
                math = (math[:start] + "\\Bigl" + math[start + len("\\left"):right] + "\\Bigr"
                        + math[right + len("\\right"):])
        count += math != m.group(1)
        return f"${math}$"

    return _INLINE_BRACKETS_RE.sub(replace, text), count


def _all_contiguous_concats(pieces):
    """Every contiguous concatenation ``"".join(pieces[i:j])`` for
    ``0 <= i < j <= len(pieces)`` -- i.e. every combination
    :func:`_pack_greedy` could plausibly consider putting on one line."""
    n = len(pieces)
    return ["".join(pieces[i:j]) for i in range(n) for j in range(i + 1, n + 1)]


def _width_requests(terms, styles=("",)):
    """The snippets whose widths decide where a row goes on over: every run
    of its `terms`, every run of a term's factors, and the same for what's in
    each long fraction or pair of brackets in them. The sides of a fraction
    can have two sizes (see :func:`_side_on_lines`). For the items of a list,
    each one is enough (see :func:`_run_width`)."""
    runs = [*terms, "".join(terms)] if _is_list(terms) else _all_contiguous_concats(terms)
    for term in terms:
        factors = _factors(term)
        if len(factors) > 1:
            runs += _all_contiguous_concats(factors)
    yield from (style + run.strip() for style in styles for run in runs)
    for term in terms:
        for start, end, spans in _nested(term):
            if end - start < _SHORT_GROUP:
                continue
            yield term[start:end]
            for first, last in spans:
                if len(spans) == 2:
                    yield from _width_requests(_row_terms(term[first:last]), ("", _TEXT_STYLE))
                else:
                    yield from _width_requests(_bracket_terms(term[first:last]))


def collect_width_measurement_requests(nb: dict[str, Any]) -> list[str]:
    """Collect every LaTeX snippet whose real rendered width is needed to
    decide how :func:`convert_notebook_long_rows` should wrap a row: each
    ``align`` block's shared column-1 content (see :func:`_row_lhs` --
    every row in the block, even an empty-column-1 continuation row,
    loses this much width to it once amsmath lays out the 2-column
    environment), and, for each of its rows, every contiguous
    concatenation of its top-level +/- terms (see :func:`_row_terms`) --
    covering the full row itself, each individual term, and every
    combination :func:`_pack_greedy` might consider putting on one line,
    all measured directly rather than approximated by summing
    individually-measured pieces -- plus, for a term with no +/- of its
    own (so it can't be split any other way), every contiguous
    concatenation of its own top-level ``\\cdot`` sub-pieces, the fallback
    split point for a single, very wide product chain, and the same for
    what's in a long fraction or pair of brackets, which goes on over lines
    of its own if that's too wide (see :func:`_break_inside`). A
    multi-column block (see :func:`_is_multicolumn_block`) instead gets one
    ``aligned`` snippet per layout :func:`wrap_multicolumn_block` might pick.
    A line of a ``gather`` block is measured whole too: it's only broken if
    it's too wide.

    :returns: a list of distinct snippets, in first-seen order
    """
    seen = dict.fromkeys(line for text in _iter_equation_texts(nb) for line in _gather_lines(text))
    for raw_rows in _iter_align_blocks(nb):
        if _is_multicolumn_block(raw_rows):
            # every layout wrap_multicolumn_block might pick
            for _, rows in _grid_candidates(raw_rows):
                seen.setdefault(_aligned_snippet(rows), None)
            continue
        for lhs in filter(None, map(_row_lhs, raw_rows)):
            seen.setdefault(lhs, None)
        for raw_row in raw_rows:
            for row in split_progression_row(raw_row):
                for snippet in _width_requests(_row_terms(row.strip())):
                    seen.setdefault(snippet.strip(), None)
    for text in _iter_equation_texts(nb):
        for m in _INLINE_BRACKETS_RE.finditer(text):
            if len(m.group(1)) >= _SHORT_GROUP:
                seen.setdefault(_TEXT_STYLE + m.group(1).strip(), None)
    return list(seen)


def _parse_latex_dimen(s):
    """Parse a LaTeX dimension string like ``123.456pt`` (as printed by
    ``\\the\\somelength``) to a float number of points."""
    s = s.strip()
    if s.endswith("pt"):
        s = s[:-2]
    return float(s)


#: Greek letters in upright text, ``\mathrm{\Delta {}^{\circ}C}`` or
#: ``\mathrm{\mu m}``: unicode-math sets ``\mathrm`` in the text font, which has
#: none of them, so xelatex and lualatex drop them with only a line in the log,
#: and a temperature difference in Δ°C reads as a temperature. There the letter
#: is set upright from the math font. Elsewhere (``\fam`` is -1 in plain math)
#: it stays as it was. A micro sign in math is ``\mu`` (:func:`_micro_signs`).
#: pdflatex, without unicode-math, needs none of this.
_GREEK_IN_TEXT = (
    r"\makeatletter\ifdefined\AddToHook\AddToHook{begindocument/end}{\ifdefined\symup"
    r"\@for\kj@g:=Gamma,Delta,Theta,Lambda,Xi,Pi,Sigma,Upsilon,Phi,Psi,Omega,mu\do{"
    r"\expandafter\let\csname kj@\kj@g\expandafter\endcsname\csname\kj@g\endcsname"
    r"\expandafter\edef\csname\kj@g\endcsname{\noexpand\ifnum\noexpand\fam=-1 "
    r"\expandafter\noexpand\csname kj@\kj@g\endcsname\noexpand\else{\noexpand\fam=-1 "
    r"\noexpand\symup{\expandafter\noexpand\csname kj@\kj@g\endcsname}}\noexpand\fi}}"
    r'\begingroup\lccode`\~="B5 \lowercase{\endgroup\def~}{\mu}\mathcode"B5="8000 '
    r"\fi}\fi\makeatother"
)

#: ``\boldsymbol`` in bold. It asks for the math font's bold version, and
#: Latin Modern Math, which xelatex and lualatex print with, has none: a
#: vector's symbol printed like any other, with no warning. The bold letters,
#: Greek letters and digits are characters of their own in that font, and
#: ``\symbf`` takes those. The old command around it keeps what it did do:
#: units (``\mathrm``) in bold, from the text font. ``bold-style=ISO`` slants
#: the letters, as in the notebook. pdflatex has a bold math font.
_BOLD_IN_MATH = (
    r"\makeatletter\ifdefined\AddToHook"
    r"\@ifpackageloaded{unicode-math}{\unimathsetup{bold-style=ISO}}{\PassOptionsToPackage{bold-style=ISO}{unicode-math}}"
    r"\protected\def\kj@symbf#1{\kj@boldsymbol{\symbf{#1}}}"
    r"\AddToHook{begindocument/end}{\ifdefined\symbf\let\kj@boldsymbol\boldsymbol\let\boldsymbol\kj@symbf\fi}"
    r"\fi\makeatother"
)


def _micro_signs(latex):
    """`latex` with the Greek letter μ (U+03BC), which kiloJoule's units have
    (``\\mathrm{μm}``), as the micro sign µ (U+00B5). The text fonts have only
    the micro sign, so 1.5 μm printed as 1.5 m. File names of images are kept."""
    return re.sub(
        r"(\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\})|\u03bc",
        lambda m: m.group(1) or "\u00b5",
        latex,
    )


def _hex_colors(latex):
    """`latex` with a style's ``\\color{#RRGGBB}`` as LaTeX spells it"""
    from ..styles import for_latex

    return for_latex(latex)


def measure_latex_widths(snippets: list[str], engine: str, margin: str = "0.75in",
                         cwd: str | Path = ".") -> tuple[float | None, dict[str, float]]:
    """Compile a minimal standalone document that measures the real
    rendered width of each string in `snippets` (each treated as
    display-style math -- e.g. as it would render inside ``align``) via
    ``\\settowidth``, plus the page's ``\\textwidth`` under `margin` (the
    same margins :func:`~kilojoule.export.export_pdf` applies to the real
    document, via :func:`patch_margins`) -- so wrapping decisions can be
    based on actual TeX metrics instead of a character/term-count proxy.

    The usable width of a row with no number is ``\\textwidth`` itself. One
    with a number needs room for it too (:data:`_TAG_RESERVE_PT`), or amsmath
    puts the number under the row.
    :func:`collect_width_measurement_requests` measuring real term
    *combinations* directly, rather than approximating a combined width by
    summing pieces measured individually, accounts for the actual
    remaining gap.

    A snippet that fails to compile on its own (e.g. one produced by row/term
    splitting produced with unbalanced delimiters -- shouldn't happen, but
    this is a safety net) is simply missing from the returned dict rather
    than aborting the whole measurement pass; :func:`wrap_row_using_widths`
    treats a missing width as "leave this row alone".

    :param snippets: LaTeX math snippets to measure
    :param engine: LaTeX engine executable to compile with (e.g. `"xelatex"`)
    :param margin: page margin on every side, as a LaTeX length (Default value = "0.75in")
    :param cwd: directory to compile (and clean up after itself) in (Default value = ".")
    :returns: `(row_width_pt, {snippet: width_pt})` -- `row_width_pt` is
        `None` if it couldn't be recovered (measurement compile failed
        entirely)
    """
    snippets = list(dict.fromkeys(snippets))  # de-dup, keep order
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage{amsmath}",
        # nbconvert's template loads amssymb too, before unicode-math: a
        # style's check mark or filled diamond (kiloJoule's styles by role)
        # is measured, not an error, under pdfLaTeX
        r"\usepackage{amssymb}",
        r"\usepackage{cancel}",
        # nbconvert's template loads xcolor too: \color in a row (kiloJoule's
        # styles by role) is measured, not an error
        r"\usepackage{xcolor}",
        r"\usepackage{geometry}",
        r"\geometry{verbose,tmargin=%s,bmargin=%s,lmargin=%s,rmargin=%s}"
        % (margin, margin, margin, margin),
        # Match nbconvert's own LaTeX template's font setup exactly: on
        # xelatex/lualatex it loads unicode-math, which switches the math
        # font to Latin Modern Math -- noticeably different metrics from
        # plain LaTeX's default (Computer Modern) -- so a measurement
        # compiled without it would be systematically off from how the
        # real document actually renders.
        r"\usepackage{iftex}",
        r"\ifPDFTeX",
        r"  \usepackage[T1]{fontenc}",
        r"\else",
        r"  \usepackage{fontspec}",
        r"  \usepackage{unicode-math}",
        r"\fi",
        _GREEK_IN_TEXT,
        _BOLD_IN_MATH,
        r"\newlength{\kjmeasuredlen}",
        r"\begin{document}",
        r"\typeout{KJ-TEXTWIDTH=\the\textwidth}",
    ]
    for i, snippet in enumerate(snippets):
        # Every kilojoule row has exactly one "&" (its align column
        # marker, right before the "="), at the very start for a
        # continuation row or in the middle of an opening "LHS &= ..."
        # row -- either way, "&" is only valid as an align/tabular column
        # separator, and is a hard LaTeX error ("Misplaced alignment tab
        # character") in the plain $...$ this snippet gets measured in,
        # which silently truncates (rather than fails outright) under
        # nonstopmode, corrupting the measured width. Since it renders as
        # a zero-width alignment point in the real align row anyway (not
        # part of the content's own visual width), just drop it before
        # measuring -- while still storing the result under the
        # snippet's original (unstripped) text below, so callers'
        # lookups by the original text still find it. Only the row's own
        # "&" are dropped: one inside a nested environment (the
        # `aligned` of a multi-column layout, a matrix) or an escaped
        # "\&" is real content.
        # A long array is measured as it's printed, with its first and last
        # values (see `shorten_long_matrices`).
        measured_snippet = _shorten_matrices("".join(_alignment_cells(snippet)))[0]
        lines.append(r"\settowidth{\kjmeasuredlen}{$\displaystyle %s$}" % _hex_colors(_micro_signs(measured_snippet)))
        lines.append(r"\typeout{KJ-WIDTH-%d=\the\kjmeasuredlen}" % i)
    lines.append(r"\end{document}")

    cwd = Path(cwd)
    # a name of its own: another process may be exporting another notebook in this folder
    tex_path = cwd / f"kj-measure-{os.getpid()}.tex"
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        result = subprocess.run(
            [engine, "-interaction=nonstopmode", tex_path.name],
            cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log = (result.stdout or "") + (result.stderr or "")
    finally:
        for ext in (".tex", ".aux", ".log", ".pdf", ".out"):
            p = tex_path.with_suffix(ext)
            if p.exists():
                p.unlink()

    row_width = None
    widths = {}
    for line in log.splitlines():
        if line.startswith("KJ-TEXTWIDTH="):
            row_width = _parse_latex_dimen(line[len("KJ-TEXTWIDTH="):])
        elif line.startswith("KJ-WIDTH-"):
            idx_str, _, val = line[len("KJ-WIDTH-"):].partition("=")
            try:
                widths[snippets[int(idx_str)]] = _parse_latex_dimen(val)
            except (ValueError, IndexError):
                pass
    return row_width, widths


# A small residual buffer for whatever _pack_greedy can't measure
# directly -- mainly the boundary between a \cdot-expanded term and its
# top-level neighbors (see wrap_row_using_widths), which isn't among the
# combinations collect_width_measurement_requests pre-measures. At the
# cost of occasionally wrapping a row slightly before it strictly needs
# to.
_WIDTH_SAFETY_MARGIN_PT = 5.0

# amsmath's horizontal gap between align's two columns (2*\arraycolsep by
# default) -- not exposed as a single documented length, and not
# practical to measure directly: the narrowing it causes only shows up
# once a *second* row shares the block's column-1 width (see
# _row_lhs), which a single measured row can't exercise on its own. So
# it's approximated with this constant rather than measured.
_INTERCOLUMN_GAP_PT = 10.0

# Room a row needs for its equation number: a 3-digit "(000)" (~25pt at 11pt) plus amsmath's \mintagsep
# (0.5em). Without it, a row that just fits the page has its number moved
# onto a line of its own.
_TAG_RESERVE_PT = 30.0

# The space before a line that a row goes on over: \quad, 1 em of 11 pt type
_QUAD_PT = 11.0

# The space after a comma in math, and the room for a pair of brackets that is
# several lines tall: such brackets are wider than the ones beside one line
_COMMA_SPACE_PT = 2.0
_TALL_BRACKETS_PT = 20.0


def _run_width(pieces, widths, style=""):
    """The width of `pieces` one after the other, or None if it wasn't
    measured. The items of a list are added up, with the space after each
    comma: a long list has too many runs to measure them all."""
    width = widths.get(style + "".join(pieces).strip())
    if width is not None or not _is_list(pieces):
        return width
    each = [widths.get(style + piece.strip()) for piece in pieces]
    return None if None in each else sum(each) + _COMMA_SPACE_PT*(len(each) - 1)


def _pack_greedy(pieces, widths, safe_width, later_width=None, style=""):
    """Greedily accumulate `pieces` onto as few lines as possible without
    a line's cumulative width exceeding `safe_width`, extending each line
    as far as the *real measured width of that exact combination*
    (``widths["".join(pieces[i:j])]``, from
    :func:`collect_width_measurement_requests` via
    :func:`measure_latex_widths`) allows -- not an approximation summed
    from individually-measured pieces, which loses the real inter-piece
    kerning and so can undershoot the true combined width. Stops
    extending (rather than guessing) at a combination that wasn't
    pre-measured; this only ever *combines* pieces, never splits one
    further, so a piece wider than `safe_width` on its own (or with an
    unmeasured combination) still ends up alone on its own line.

    :param later_width: the same for the lines after the first, if they have less room
    :param style: what sets the size of the lines, as in `widths` (:data:`_TEXT_STYLE`)
    :returns: a list of joined-piece strings, one per resulting line
    """
    lines = []
    i, n = 0, len(pieces)
    while i < n:
        end = i + 1
        for candidate_end in range(i + 2, n + 1):
            w = _run_width(pieces[i:candidate_end], widths, style)
            if w is None or w > (later_width if lines and later_width is not None else safe_width):
                break
            end = candidate_end
        lines.append("".join(pieces[i:end]))
        i = end
    return lines


def _on_lines(terms, widths, room, later, style="", whole=False):
    """`terms`, those of a row or of one side of a fraction, on as few lines
    as they fit on: a term that's too wide is split at its ``\\cdot``s, and a
    piece that's still too wide has what's in its fraction or brackets on
    lines of its own (see :func:`_break_inside`).

    :param room: the width there is for the first line, in points
    :param later: the same for the other lines
    :param style: what sets the size of the lines, as in `widths`
    :param whole: keep every fraction and pair of brackets whole
    """
    def too_wide(piece, room):
        width = widths.get(style + piece.strip())
        return width is not None and width > room

    pieces = []
    for term in terms:
        pieces.extend(_factors(term) if too_wide(term, min(room, later)) else [term])
    for index, piece in enumerate(pieces):
        if not whole and too_wide(piece, later if index else room):
            pieces[index] = _break_inside(piece, widths, later if index else room)
    return [line.strip() for line in _pack_greedy(pieces, widths, room, later, style)]


def _break_inside(piece, widths, room):
    """`piece`, which is too wide for `room` and has no place to split it,
    with what's in its widest fraction or pair of brackets over several
    lines. Unchanged if that doesn't help."""
    nested = [(widths.get(piece[start:end].strip(), 0.0), start, spans) for start, end, spans in _nested(piece)]
    if not nested:
        return piece
    width, _, spans = max(nested)
    whole = widths[piece.strip()]
    for first, last in reversed(spans):
        inner = piece[first:last]
        if len(spans) == 2:
            new = _side_on_lines(inner, widths, room - (whole - width))
        else:
            inside = widths.get(inner.strip(), width)
            new = _bracket_on_lines(inner, widths, room - (whole - width) - max(width - inside, _TALL_BRACKETS_PT))
        piece = piece[:first] + new + piece[last:]
    return piece


def _aligned_lines(lines, style="", indent=""):
    """`lines` one under the other, as one piece of a row"""
    return f"\\begin{{aligned}}& {style}" + f" \\\\ &{indent}{style}".join(lines) + "\\end{aligned}"


def _bracket_on_lines(inner, widths, room):
    """What's in a pair of brackets, over several lines"""
    lines = _on_lines(_bracket_terms(inner), widths, room, room)
    if lines == [inner.strip()]:
        return inner
    return lines[0] if len(lines) == 1 else _aligned_lines(lines)


def _side_on_lines(side, widths, room):
    """The numerator or denominator `side`, over several lines if it's wider
    than `room`: at a row's own size if it fits like that, or as small as a
    fraction sets it. Only if neither does is a fraction or a pair of brackets
    in it broken too."""
    if widths.get(_TEXT_STYLE + side.strip(), 0.0) <= room:
        return side
    terms, later = _row_terms(side), room - _QUAD_PT
    for style in ("", _TEXT_STYLE):
        lines = _on_lines(terms, widths, room, later, style, whole=True)
        if all(widths.get(style + line, 0.0) <= (later if index else room) for index, line in enumerate(lines)):
            break
    else:
        style, lines = "", _on_lines(terms, widths, room, later)
    if lines == [side.strip()]:
        return side
    return _aligned_lines(lines, style, "\\quad{}")


def wrap_row_using_widths(row: str, widths: dict[str, float], row_width: float,
                          later_width: float | None = None) -> list[str]:
    """Break one ``align`` row (already past :func:`split_progression_row`)
    onto multiple continuation lines, greedily packing pieces by their
    real measured width (from :func:`measure_latex_widths`, via
    :func:`_pack_greedy`) rather than a character/term-count proxy.
    Splits at top-level ``+``/``-`` term boundaries first (see
    :func:`_row_terms`); a term that's still too wide standalone is
    further broken at its top-level ``\\cdot`` boundaries (see
    :func:`_top_level_cdot_positions`) -- the fallback for a single, very
    wide product chain with no ``+``/``-`` to split at all. A fraction or
    a pair of brackets that's too wide by itself has what's in it over
    several lines (see :func:`_break_inside`).

    Leaves `row` unchanged if its width (or `row_width`) wasn't
    successfully measured, if it already fits within `row_width` (less
    :data:`_WIDTH_SAFETY_MARGIN_PT`), if it has no split point at any
    level, or if it's a multi-column row (see :func:`_is_multicolumn_row`).

    A note at the end of the row stays whole, and has a line of its own if
    there's no room for it after the last term.

    :param row_width: usable width of one ``align`` row, in
        points, from :func:`measure_latex_widths`
    :param later_width: the same for the lines the row goes on over,
        which don't have the left column's width; `row_width` if not given
    :returns: a list of row fragments (`[row]` unchanged if no wrap is needed)
    """
    if _is_multicolumn_row(row):
        return [row]
    full_width = widths.get(row.strip())
    if full_width is None or row_width is None:
        return [row]
    safe_width = row_width - _WIDTH_SAFETY_MARGIN_PT
    if full_width <= safe_width:
        return [row]
    later = safe_width if later_width is None else later_width - _WIDTH_SAFETY_MARGIN_PT - _QUAD_PT

    lines = _on_lines(_row_terms(row), widths, safe_width, later)
    if lines == [row.strip()]:
        return [row]  # too wide, but nothing to split at -- leave it be
    return [lines[0]] + [("&" if _note_start(line) == 0 else "&\\quad{}") + line for line in lines[1:]]


def _wrapped_rows(raw_rows, ends, numbers, env, widths, row_width):
    """The rows of one block, a step of a progression on each and none too
    wide for the page, what ends each, and how many were split

    :param numbers: the number of each of `raw_rows` (see :func:`_split_numbers`)
    :param env: the block's environment, ``align`` or ``align*``
    """
    # The widest left side in the block sets the width of its left
    # column, which every row has: a row loses what its own left side
    # doesn't fill of it, and a line with none (another step, or one a
    # row goes on over) loses all of it.
    lefts = [_row_lhs(raw_row) for raw_row in raw_rows]
    column = max((widths.get(left, 0.0) for left in lefts if left), default=0.0)
    n_split = 0

    def room(own):
        if row_width is None or own == column:
            return row_width
        return row_width - (column - own) - _INTERCOLUMN_GAP_PT

    out_rows, out_ends = [], []
    for raw_row, left, row_end, number in zip(raw_rows, lefts, ends, numbers):
        pieces = []
        split_rows = split_progression_row(raw_row)
        if len(split_rows) > 1:
            n_split += 1
        for index, sr in enumerate(split_rows):
            own = widths.get(left, 0.0) if left and index == 0 else 0.0
            first = room(own)
            if first is not None and index == 0 and number is not None:
                first -= _TAG_RESERVE_PT  # the number is beside the first line
            wrapped_rows = wrap_row_using_widths(sr, widths, first, room(0.0))
            if wrapped_rows != [sr]:
                n_split += 1
            pieces.extend(wrapped_rows)
        out_rows += _one_number(pieces, number, env)
        # the space asked for after a row goes after its last line
        out_ends += ["\\\\"] * (len(out_rows) - len(out_ends) - 1) + [row_end]
    return out_rows, out_ends, n_split


def convert_long_rows_to_multiline(text: str, widths: dict[str, float], row_width: float) -> tuple[str, int]:
    """Rewrite every ``\\begin{align}...\\end{align}`` block in `text`:
    split any row with a multi-step symbolic-=-substituted-=-numeric
    progression (see :func:`split_progression_row`) onto its own
    ``&=``-aligned row per step, then wrap any row still too wide at its
    ``+``/``-`` term boundaries by real measured width (see
    :func:`wrap_row_using_widths`) -- so what was one very wide line
    becomes several narrower ones either way, whether it was wide from
    chaining several `=` steps or from one expression with many
    added/subtracted terms. A block of side-by-side ``symbol = value``
    columns is instead wrapped between column pairs (see
    :func:`wrap_multicolumn_block`). A line of a ``gather`` block is only
    rewritten if it's too wide, as the rows of an ``aligned``.

    Safe to call on any text containing raw embedded LaTeX (a markdown
    cell's source, or a ``text/markdown`` cell output) -- pandoc passes a
    recognized math environment like ``align`` through to its LaTeX output
    verbatim, so this transform on the pre-pandoc text maps 1:1 onto the
    generated ``.tex``.

    :param widths: `{snippet: width_pt}`, from :func:`measure_latex_widths`
    :param row_width: usable width of one ``align`` row, in
        points, from :func:`measure_latex_widths`
    :returns: `(new_text, n_rows_split)`
    """
    n_split = 0

    def _replace(m):
        nonlocal n_split
        raw_rows, ends = _split_rows(m.group(1))
        if not raw_rows:
            return m.group(0)
        raw_rows, numbers = _split_numbers(raw_rows)
        env = "align*" if "*}" in m.group(0)[:14] else "align"
        if env == "align*":
            numbers = [number or None for number in numbers]  # only a \tag is one there
        if _is_multicolumn_block(raw_rows):
            out_rows = wrap_multicolumn_block(raw_rows, widths, row_width, numbered=env == "align")
            if len(out_rows) == len(raw_rows):
                return m.group(0)  # fits as written
            n_split += len(out_rows) - len(raw_rows)
            cols = next(cols for cols, rows in _grid_candidates(raw_rows) if rows == out_rows)
            out_rows, out_ends = [], []
            for raw_row, row_end, number in zip(raw_rows, ends, numbers):
                pieces = _grid_rows([raw_row], cols)
                out_rows += _one_number(pieces, number, env)
                out_ends += ["\\\\"] * (len(pieces) - 1) + [row_end]
            return f"\\begin{{{env}}}\n{_joined_rows(out_rows, out_ends)}\n\\end{{{env}}}"
        out_rows, out_ends, n = _wrapped_rows(raw_rows, ends, numbers, env, widths, row_width)
        n_split += n
        return f"\\begin{{{env}}}\n{_joined_rows(out_rows, out_ends)}\n\\end{{{env}}}"

    def _replace_lines(m):
        nonlocal n_split
        env, body = m.groups()
        written, done = "", 0
        for start, end in _gather_line_spans(body):
            line = _gather_line(body[start:end])
            width = widths.get(line)
            if width is None or row_width is None:
                continue
            has_number = not env.endswith("*") and not _NOTAG_RE.search(body[start:end])
            room = row_width - _TAG_RESERVE_PT if has_number else row_width
            if width <= room - _WIDTH_SAFETY_MARGIN_PT:
                continue
            rows, ends = _gather_line_rows(line)
            out_rows, out_ends, n = _wrapped_rows(rows, ends, [None]*len(rows), "align*", widths, room)
            if n:
                n_split += n
                at = body.index(line, start)
                written += (body[done:at] + "\\begin{aligned}\n" + _joined_rows(out_rows, out_ends)
                            + "\n  \\end{aligned}")
                done = at + len(line)
        return f"\\begin{{{env}}}{written}{body[done:]}\\end{{{env}}}"

    new_text = _GATHER_ENV_RE.sub(_replace_lines, _ALIGN_ENV_RE.sub(_replace, text))
    return new_text, n_split


def convert_notebook_long_rows(nb: dict[str, Any], widths: dict[str, float], row_width: float) -> int:
    """Apply :func:`convert_long_rows_to_multiline` to every markdown
    cell's source and every code cell's ``text/markdown`` or ``text/latex``
    output in `nb` (mutates `nb` in place).

    :returns: total number of rows split
    """
    n_split = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            source = cell.get("source", "")
            was_list = isinstance(source, list)
            text = "".join(source) if was_list else source
            if not _LONG_ROWS_RE.search(text) and "\\left" not in text:
                continue
            new_text, n = convert_long_rows_to_multiline(text, widths, row_width)
            new_text, opened = _open_inline_brackets(new_text, widths, row_width)
            n += opened
            if n:
                n_split += n
                cell["source"] = new_text.splitlines(keepends=True) if was_list else new_text
        elif cell.get("cell_type") == "code":
            for output in cell.get("outputs", []) or []:
                data = output.get("data") or {}
                for key in _ALIGN_OUTPUT_MIMETYPES:
                    if key not in data:
                        continue
                    src = data[key]
                    was_list = isinstance(src, list)
                    joined = "".join(src) if was_list else src
                    if not _LONG_ROWS_RE.search(joined) and "\\left" not in joined:
                        continue
                    new_text, n = convert_long_rows_to_multiline(joined, widths, row_width)
                    new_text, opened = _open_inline_brackets(new_text, widths, row_width)
                    n += opened
                    if n:
                        n_split += n
                        data[key] = new_text.splitlines(keepends=True) if was_list else new_text
    return n_split


def number_by_first_row(nb: dict[str, Any]) -> int:
    """Put the number of a solution's step beside the first of its rows,
    where an ``align`` has it (mutates `nb` in place). The step is an
    ``aligned`` in a ``gather``, and LaTeX would put the number at its
    middle, on top of a row as wide as the page. Only LaTeX knows the
    ``[t]`` that does it, so what the notebook shows can't have it.

    :returns: number of steps changed
    """
    n_changed = 0

    def first_row(m):
        nonlocal n_changed
        env, body = m.groups()
        if env.endswith("*"):
            return m.group(0)
        pieces, done = [], 0
        for start, end in _gather_line_spans(body):
            line = body[start:end]
            if line.lstrip().startswith("\\begin{aligned}") and not _NOTAG_RE.search(line):
                at = start + line.index("{aligned}") + len("{aligned}")
                pieces.append(body[done:at] + "[t]")
                done = at
                n_changed += 1
        return f"\\begin{{{env}}}{''.join(pieces)}{body[done:]}\\end{{{env}}}"

    for cell in nb.get("cells", []):
        for output in cell.get("outputs") or []:
            data = output.get("data") or {}
            for key in _ALIGN_OUTPUT_MIMETYPES:
                if key in data:
                    text = "".join(data[key])
                    new = _GATHER_ENV_RE.sub(first_row, text)
                    if new != text:
                        data[key] = new.splitlines(keepends=True) if isinstance(data[key], list) else new
    return n_changed


# ---------------------------------------------------------------------------
# Insert a blank line before a Markdown list that immediately follows
# non-blank, non-list text
# ---------------------------------------------------------------------------
# Matches a bullet ("-"/"*"/"+") or ordered ("1." / "1)") list item start.
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def ensure_blank_lines_before_lists(nb: dict[str, Any]) -> int:
    """Insert a blank line before a Markdown list that immediately follows
    non-blank, non-list text, in every markdown cell's source (mutates `nb`
    in place).

    Unlike the lenient (CommonMark/GFM-style) renderer nbconvert's HTML
    exporter uses for markdown -- where a list can freely interrupt a
    paragraph -- pandoc's own default markdown dialect (used by nbconvert's
    LaTeX exporter) requires a preceding blank line to recognize a list as
    a list at all; without one, the item lines collapse into a single
    run-on paragraph (each ``- `` marker becomes a literal ``-`` in the
    text) instead of becoming an ``itemize``/``enumerate``. This is exactly
    why the same source renders as a proper list in the HTML export but
    not the PDF one.

    :returns: number of list starts a blank line was inserted before
    """
    n_fixed = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", "")
        was_list = isinstance(source, list)
        lines = source if was_list else source.splitlines(keepends=True)
        new_lines = []
        prev_has_content = False
        prev_is_list_item = False
        for line in lines:
            is_list_item = bool(_LIST_ITEM_RE.match(line))
            if is_list_item and prev_has_content and not prev_is_list_item:
                new_lines.append("\n")
                n_fixed += 1
            new_lines.append(line)
            prev_is_list_item = is_list_item
            prev_has_content = bool(line.strip())
        if was_list:
            cell["source"] = new_lines
        else:
            cell["source"] = "".join(new_lines)
    return n_fixed


# ---------------------------------------------------------------------------
# Equation labels: kilojoule's live numbers back to LaTeX's
# ---------------------------------------------------------------------------
# kilojoule numbers a labeled equation itself in the notebook, as
# "\tag{3} %kilojoule-label{eq:energy}" (KaTeX, VS Code's math renderer,
# has no \label), and shows a reference in %%kilojoule text as
# "<!--kilojoule-eqref{eq:energy}-->(3)<!--/kilojoule-eqref-->", and in
# the math of the solver's steps as "\text{(3)}" after a line
# "%kilojoule-eqref{eq:energy}".
# These are the forms kilojoule._showcalc.labels writes.
_KILOJOULE_TAG_RE = re.compile(r"\\tag\{[^{}]*\}\s*%kilojoule-label\{([^{}\s]+)\}")
_KILOJOULE_REF_RE = re.compile(
    r"<!--kilojoule-(eqref|ref)\{([^{}\s]+)\}-->.*?<!--/kilojoule-\1-->", re.S
)
_KILOJOULE_STEP_REF_RE = re.compile(r"%kilojoule-eqref\{([^{}\s]+)\}\s*\\text\{\(\d+\)\}")


def restore_equation_labels(nb: dict[str, Any]) -> int:
    r"""Turn kilojoule's equation numbers back into LaTeX labels and
    references, in every markdown cell's source and every code cell's
    ``text/markdown``/``text/latex`` output (mutates `nb` in place): a
    ``\tag{3} %kilojoule-label{eq:energy}`` becomes ``\label{eq:energy}``,
    so LaTeX numbers the equation by its place in the document, and a
    reference kilojoule showed as its number becomes ``\eqref{eq:energy}``
    (``\ref{...}``) again.

    :returns: number of labels and references restored
    """
    count = 0
    numbered = set()

    def label(m):
        nonlocal count
        count += 1
        if m.group(1) in numbered:
            # shown again, as a check with its values is: it keeps its number
            return r"\tag{\ref{" + m.group(1) + "}}"
        numbered.add(m.group(1))
        return r"\label{" + m.group(1) + "}"

    def reference(m):
        nonlocal count
        count += 1
        return "\\" + m.group(1) + "{" + m.group(2) + "}"

    def step_reference(m):
        nonlocal count
        count += 1
        return r"\text{\eqref{" + m.group(1) + "}}"

    def fix_text(src):
        was_list = isinstance(src, list)
        text = "".join(src) if was_list else src
        if "kilojoule-" not in text:
            return src
        new = _KILOJOULE_REF_RE.sub(reference, _KILOJOULE_TAG_RE.sub(label, text))
        new = _KILOJOULE_STEP_REF_RE.sub(step_reference, new)
        return new.splitlines(keepends=True) if was_list else new

    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            cell["source"] = fix_text(cell.get("source", ""))
        elif cell.get("cell_type") == "code":
            for out in cell.get("outputs", []) or []:
                data = out.get("data") or {}
                for key in ("text/markdown", "text/latex"):
                    if data.get(key) is not None:
                        data[key] = fix_text(data[key])
    return count


# ---------------------------------------------------------------------------
# Footnotes: the marks and the list kilojoule shows, as LaTeX footnotes
# ---------------------------------------------------------------------------
# kilojoule lists a cell's footnotes at the end of its output, and says
# which mark and which note belong together: '<sup data-kilojoule-note="1">'
# in text, "%kilojoule-note{1}" at the end of a line of math, and
# '<small data-kilojoule-note="1">' in the list. These are the forms
# kilojoule._showcalc.notes writes.
_NOTE_RE = re.compile(r'<small data-kilojoule-note="(\d+)"><sup>([^<]*)</sup> (.*?)</small>', re.S)
_NOTE_LIST_RE = re.compile(rf"\s*<hr data-kilojoule-notes[^>]*>\s*(?:{_NOTE_RE.pattern}(?:<br>)?\s*)+", re.S)
_NOTE_TEXT_MARK_RE = re.compile(r'<sup data-kilojoule-note="(\d+)">[^<]*</sup>')
_NOTE_MATH_MARK_RE = re.compile(
    r"\\,\{\}\^\{(?:[^{}]|\{[^{}]*\})*\}(\s*\\tag\{[^{}]*\}\s*%kilojoule-label\{[^{}\s]+\})?"
    r"[ \t]*%kilojoule-note\{(\d+)\}"
)
_NOTED_BLOCK_RE = re.compile(r"\\begin\{([a-z]+\*?)\}(?:(?!\\end\{\1\}).)*%kilojoule-note\{(\d+)\}.*?\\end\{\1\}"
                             r"(?:[ \t]*\n?[ \t]*\$\$)?", re.S)


def footnotes_to_latex(text: str) -> tuple[str, int]:
    r"""`text`, the Markdown of a cell's output, with the footnotes kilojoule
    listed at its end as real ones, for pandoc

    A mark in text becomes Markdown's own footnote (``[^kj1]``), which
    pandoc makes a ``\footnote``. A ``\footnote`` inside ``align`` prints
    its mark and loses its text, so there the mark is a ``\footnotemark``
    and the text a ``\footnotetext`` right after the block, with no page
    break between them.

    :returns: `(text, number of footnotes)`
    """
    listed = _NOTE_LIST_RE.search(text)
    if listed is None:
        return text, 0
    notes = {m.group(1): m.group(3) for m in _NOTE_RE.finditer(listed.group(0))}
    text = text[:listed.start()] + "\n\n" + text[listed.end():]

    def after_block(m):
        block = _NOTE_MATH_MARK_RE.sub(lambda mark: r"\,\footnotemark{}" + (mark.group(1) or ""), m.group(0))
        return (f"`\\postdisplaypenalty=10000 `{{=latex}}\n\n{block}\n\n"
                f"`\\postdisplaypenalty=0\\footnotetext{{`{{=latex}}{notes[m.group(2)]}`}}`{{=latex}}")

    text = _NOTED_BLOCK_RE.sub(after_block, text)
    named = dict.fromkeys(m.group(1) for m in _NOTE_TEXT_MARK_RE.finditer(text))
    text = _NOTE_TEXT_MARK_RE.sub(lambda m: f"[^kj{m.group(1)}]", text).rstrip()
    text += "".join(f"\n\n[^kj{n}]: {notes[n]}" for n in named) + "\n"
    return text, len(notes)


def restore_footnotes(nb: dict[str, Any]) -> int:
    """Make LaTeX footnotes of those listed at the end of each code cell's
    ``text/markdown`` outputs (mutates `nb` in place): see
    :func:`footnotes_to_latex`

    :returns: number of footnotes
    """
    count = 0
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []) or []:
            data = out.get("data") or {}
            src = data.get("text/markdown")
            if src is None:
                continue
            new, n = footnotes_to_latex("".join(src) if isinstance(src, list) else src)
            if n:
                count += n
                data["text/markdown"] = new.splitlines(keepends=True) if isinstance(src, list) else new
    return count


# ---------------------------------------------------------------------------
# The text around an equation: the line that introduces it, and the sentence
# after it that begins "where"
# ---------------------------------------------------------------------------
# kilojoule writes a formula as a report does: "Hilpert (Hilpert, 1933):", its
# equation, then "where Nu is the average Nusselt number, ...". A page must
# not end between them, as it mustn't after "Since x > 0:" over an if's lines.
_LEAD_IN_RE = re.compile(
    r"(?m)^([^\n]*:(?:\[\^[^\]\s]+\])*)[ \t]*"
    r"(?=\n\n(?:`\\postdisplaypenalty=10000 `\{=latex\}\n\n)?\\begin\{[a-z]+\*?\})")
_BLOCK_THEN_WHERE_RE = re.compile(r"(\\begin\{([a-z]+\*?)\}(?:(?!\\end\{\2\}).)*\\end\{\2\})\n\n(?=where\b)", re.S)
_NOTE_THEN_WHERE_RE = re.compile(r"(`\}`\{=latex\})\n\n(?=where\b)")


def keep_with_equation(text: str) -> tuple[str, int]:
    r"""`text`, the Markdown of a cell's output, with no page break between
    an equation and the text that belongs to it: a line ending in a colon
    just before it, and a paragraph that begins "where" just after it

    The line before gets a ``\nopagebreak``. A break after an equation is
    ``\postdisplaypenalty``'s to allow, so that is raised for the equation
    and put back where the paragraph begins. (Pandoc drops a space at the
    end of raw LaTeX, so the command before a word ends in ``{}``.)

    :returns: `(text, number of places changed)`
    """
    text, leads = _LEAD_IN_RE.subn(lambda m: m.group(1) + "`\\nopagebreak`{=latex}", text)
    text, noted = _NOTE_THEN_WHERE_RE.subn(lambda m: m.group(1) + "\n\n`\\nopagebreak{}`{=latex}", text)
    text, plain = _BLOCK_THEN_WHERE_RE.subn(
        lambda m: f"`\\postdisplaypenalty=10000 `{{=latex}}\n\n{m.group(1)}\n\n`\\postdisplaypenalty=0\\relax\\nopagebreak{{}}`{{=latex}}",
        text)
    return text, leads + noted + plain


# A "####" heading is LaTeX's \paragraph, which runs on into the text after it.
# A notebook shows a heading on a line of its own, whatever follows, so text
# after one in a cell's output starts a new line in the PDF too.
_HEADING_THEN_TEXT_RE = re.compile(r"(?m)^(#{4,6} [^\n]*\n\n)(?=[^\W_]|[$(\"'“‘](?!\$)|\*\*|_)")


def headings_on_their_own_lines(text: str) -> tuple[str, int]:
    r"""`text`, the Markdown of a cell's output, with each small heading
    (``####`` and below) that text follows on a line of its own

    Such a heading with an equation, a table or another heading after it
    already is. Before text, a ``\leavevmode\par`` ends the heading's line.

    :returns: `(text, number of headings changed)`
    """
    return _HEADING_THEN_TEXT_RE.subn(lambda m: m.group(1) + "`\\leavevmode\\par{}`{=latex}", text)



def keep_equation_text(nb: dict[str, Any]) -> int:
    """Keep each equation of the code cells' ``text/markdown`` outputs on
    the page of the text that belongs to it, and each small heading on a
    line of its own (mutates `nb` in place): see :func:`keep_with_equation`
    and :func:`headings_on_their_own_lines`

    :returns: number of places changed
    """
    count = 0
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []) or []:
            data = out.get("data") or {}
            src = data.get("text/markdown")
            if src is None:
                continue
            new, n = keep_with_equation("".join(src) if isinstance(src, list) else src)
            new, headings = headings_on_their_own_lines(new)
            n += headings
            if n:
                count += n
                data["text/markdown"] = new.splitlines(keepends=True) if isinstance(src, list) else new
    return count


# ---------------------------------------------------------------------------
# Footnotes in Markdown: [^name] where the mark goes, [^name]: the note, and
# the note can be in another of the notebook's Markdown cells
# ---------------------------------------------------------------------------
# What's a note is what's one to pandoc, which reads each cell by itself.
# vscode/media/footnotes.js has the same rules, for VS Code and JupyterLab.
_NOTE_START_RE = re.compile(r"[ \t]*\[\^([^\]\[\s^]+)\]:[ \t]*(.*)")
_QUOTE_RE = re.compile(r"(?: {0,3}> ?)+")
_FENCE_RE = re.compile(r"[ \t]*(`{3,}(?=[^`]*$)|~{3,})")
_HEADING_RE = re.compile(r" {0,3}#{1,6}(?:\s|$)")
# a mark, or code or math, which has none
_NOTE_MARK_RE = re.compile(
    r"(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)(?P=ticks)(?!`)"
    r"|\$\$.*?\$\$|(?<![\\$])\$(?![\s$])(?:\\.|(?!\n[ \t]*\n)[^\\$])+?(?<!\s)\$(?![\d$])"
    r"|\\begin\{(?P<env>[a-z]+\*?)\}.*?\\end\{(?P=env)\}"
    r"|(?<!\\)\[\^(?P<name>[^\]\[\s^]+)\]", re.S)


def _indent(line: str) -> int:
    """The columns `line` is indented by"""
    return len(line[:len(line) - len(line.lstrip(" \t"))].expandtabs(4))


def markdown_pieces(text: str) -> list[tuple[str, str, str]]:
    """The Markdown of a cell in pieces, each some whole lines of it:
    ``("text", "", text)``, ``("code", "", text)`` and, for a footnote,
    ``("note", name, note)``

    A note starts where a paragraph can. It goes on to a blank line, and
    past one while the lines are indented by four more spaces.
    """
    lines = text.split("\n")
    bare = [_QUOTE_RE.sub("", line, count=1) if _QUOTE_RE.match(line) else line for line in lines]
    pieces: list[tuple[str, str, str]] = []
    fence, item, free, n = "", False, True, 0  # free: whether a paragraph can start on this line
    while n < len(lines):
        line = bare[n]
        blank, indent, kind, ended = not line.strip(), _indent(line), "text", False
        start = _NOTE_START_RE.fullmatch(line) if free and not fence and (indent < 4 or item) else None
        if start:
            end, gap = n + 1, False
            for k in range(n + 1, len(lines)):
                if not bare[k].strip():
                    gap = True
                elif _indent(bare[k]) < indent + 4 and (gap or _NOTE_START_RE.match(bare[k])):
                    break
                else:
                    end, gap = k + 1, False
            rest = [" " * max(_indent(more) - indent - 4, 0) + more.lstrip(" \t") for more in bare[n + 1:end]]
            note = "\n".join([start.group(2), *rest]).strip()
            if note:
                pieces.append(("note", start.group(1), note))
                n = end
                continue
        if fence:
            kind = "code"
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence, ended = "", True
        elif free and not blank and indent >= 4 and not item:
            kind, ended = "code", True
        elif _FENCE_RE.match(line):
            kind, fence = "code", _FENCE_RE.match(line).group(1)
        elif _LIST_ITEM_RE.match(line):
            item = True
        elif free and not blank and indent < 2:
            item = False
        free = blank or ended or bool(_HEADING_RE.match(line))
        if pieces and pieces[-1][0] == kind:
            pieces[-1] = (kind, "", f"{pieces[-1][2]}\n{lines[n]}")
        else:
            pieces.append((kind, "", lines[n]))
        n += 1
    return pieces


def written_notes(nb: dict[str, Any]) -> list[dict[str, str]]:
    """The footnotes written in each of `nb`'s cells, by name: a Markdown
    cell's (of two with one name, the second)"""
    return [
        {name: note for kind, name, note in markdown_pieces("".join(cell.get("source", ""))) if kind == "note"}
        if cell.get("cell_type") == "markdown" else {}
        for cell in nb.get("cells", [])
    ]


def nearest_note(written: list[dict[str, str]], cell: int, name: str) -> tuple[int, str] | None:
    """The note for a mark in the cell at index `cell`, and the index of the
    cell it's in: the cell's own, or else the next one below, or else the
    nearest one above

    :param written: :func:`written_notes`
    """
    for i in [*range(cell, len(written)), *range(cell - 1, -1, -1)]:
        if name in written[i]:
            return i, written[i][name]
    return None


def share_footnotes(nb: dict[str, Any], kept: Container[int] | None = None) -> int:
    """Copy each footnote whose mark is in another cell to the end of that
    cell, or of that output, for pandoc, which reads each by itself (mutates
    `nb` in place)

    :param kept: copy only the notes of cells that aren't among these
        indices (Default value = None: every note)
    :returns: number of notes copied
    """
    written = written_notes(nb)
    if not any(written):
        return 0
    count = 0

    def with_notes(src, cell):
        nonlocal count
        text = "".join(src)
        if "[^" not in text:
            return src
        pieces = markdown_pieces(text)
        own = {name for kind, name, _ in pieces if kind == "note"}
        lent = {}
        for kind, _, part in pieces:
            for m in _NOTE_MARK_RE.finditer(part) if kind == "text" else ():
                name = m.group("name")
                found = nearest_note(written, cell, name) if name and name not in own else None
                if found and (kept is None or found[0] not in kept):
                    lent[name] = found[1]
        if not lent:
            return src
        count += len(lent)
        text = text.rstrip() + "".join(
            f"\n\n[^{name}]: " + re.sub(r"\n(?=[^\n])", "\n    ", note) for name, note in lent.items()) + "\n"
        return text.splitlines(keepends=True) if isinstance(src, list) else text

    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "markdown":
            cell["source"] = with_notes(cell.get("source", ""), i)
        for out in cell.get("outputs", []) or []:
            data = out.get("data") or {}
            if data.get("text/markdown") is not None:
                data["text/markdown"] = with_notes(data["text/markdown"], i)
    return count


def footnote_marks(nb: dict[str, Any], default: str = "symbols") -> str:
    """The kind of marks `nb`'s footnotes have as it was run:
    ``"symbols"``, ``"letters"`` or ``"numbers"``; `default` if kilojoule
    listed none"""
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []) or []:
            src = (out.get("data") or {}).get("text/markdown") or ""
            first = _NOTE_RE.search("".join(src) if isinstance(src, list) else src)
            if first:
                shown = first.group(2)
                return "numbers" if shown.isdigit() else "letters" if shown.isascii() else "symbols"
    return default


# kilojoule._showcalc.notes has the same marks. \numexpr rounds a quotient,
# so \kjletters divides by 26 only past z, where (n - 14)/26 rounds to the
# number of times 26 goes into n - 1.
_FOOTNOTE_MARKS = r"""\makeatletter
\providecommand*{\kjletters}[1]{\ifnum#1>26 \kjletters{\numexpr(#1-14)/26\relax}\@alph{\numexpr#1-26*((#1-14)/26)\relax}\else\@alph{#1}\fi}
\providecommand*{\kjsymbols}[1]{\ifcase#1\or\textdagger\or\textdaggerdbl\or\textsection\or\textparagraph\or\textbardbl
  \or\textdagger\textdagger\or\textdaggerdbl\textdaggerdbl\or\textsection\textsection\or\textparagraph\textparagraph
  \else\kjletters{\numexpr#1-9\relax}\fi}
\makeatother
"""


# pandoc 3 writes a table's footnotes with these commands, which its own
# template defines but nbconvert's doesn't: the mark in the table, and its
# text, which has to get the same mark (and link), after it
_TABLE_FOOTNOTES = r"""\makeatletter
\providecommand*{\pandocfootnotemark}[1]{\footnotemark{}\expandafter\protected@xdef\csname kjnote#1\endcsname{\@thefnmark}%
  \expandafter\global\expandafter\let\csname kjnotelink#1\endcsname\Hy@footnote@currentHref}
\providecommand{\pandocfootnotetext}[2]{{\expandafter\let\expandafter\@thefnmark\csname kjnote#1\endcsname
  \expandafter\let\expandafter\Hy@footnote@currentHref\csname kjnotelink#1\endcsname\@footnotetext{#2}}}
\makeatother
"""
# a footnote in LaTeX, as pandoc or kilojoule writes it
FOOTNOTE_RE = re.compile(r"\\(?:pandoc)?footnote")


def footnote_preamble(marks: str) -> str:
    """LaTeX for a document's preamble, before ``hyperref``, that gives its
    footnotes `marks`: symbols, which start again on each page (if the
    ``footmisc`` package is installed), letters or numbers"""
    if marks == "numbers":
        return _TABLE_FOOTNOTES
    if marks == "letters":
        return _TABLE_FOOTNOTES + _FOOTNOTE_MARKS + r"\renewcommand*{\thefootnote}{\kjletters{\value{footnote}}}" + "\n"
    return (r"\IfFileExists{footmisc.sty}{\usepackage[perpage]{footmisc}}{}" + "\n" + _TABLE_FOOTNOTES + _FOOTNOTE_MARKS
            + r"\renewcommand*{\thefootnote}{\kjsymbols{\value{footnote}}}" + "\n")


def patch_footnotes(tex_path: Path, marks: str = "symbols") -> None:
    """Give a generated `.tex` file's footnotes, if it has any, their
    `marks` (:func:`footnote_preamble`)"""
    content = tex_path.read_text(encoding="utf-8")
    anchor = r"\usepackage{hyperref}"
    if not FOOTNOTE_RE.search(content.partition(r"\begin{document}")[2]):
        return
    if anchor not in content:
        warnings.warn(
            "export_pdf(): could not find \\usepackage{hyperref} to set the "
            "footnotes' marks before -- nbconvert's LaTeX template may have "
            "changed. The footnotes will be numbered."
        )
        return
    tex_path.write_text(content.replace(anchor, footnote_preamble(marks) + anchor, 1), encoding="utf-8")



# Math regions in Markdown/LaTeX text: $$...$$, $...$, \[...\], and
# align/equation/gather/multline environments.
_MATH_REGION_RE = re.compile(
    r"\$\$.*?\$\$"
    r"|(?<!\\)\$[^$]*?(?<!\\)\$"
    r"|\\\[.*?\\\]"
    r"|\\begin\{(align|equation|gather|multline)\*?\}.*?\\end\{\1\*?\}",
    re.DOTALL,
)
# Kept identical to kilojoule.display._MULTI_SUBSCRIPT_NAME_RE.
_MULTI_SUBSCRIPT_NAME_RE = re.compile(r"(?<![\\\w])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+){2,})(?!\w)")



def fix_double_subscripts(nb: dict[str, Any]) -> int:
    r"""Inside math regions of every markdown cell's source and every code
    cell's ``text/markdown``/``text/latex`` output, rewrite each bare
    identifier with two or more unbraced subscripts (e.g. ``eta_II_DL``) as
    ``\mathtt{eta\_II\_DL}`` (mutates `nb` in place).

    Such an identifier always fails to compile with ``! Double
    subscript.``, so this only ever touches content that would otherwise
    abort the export. The usual source is a kilojoule calculation display
    that referenced an undefined variable: the display falls back to the
    raw variable name as the "numeric" value, which MathJax flags only in
    red in the notebook, but which stops LaTeX outright.

    :returns: number of identifiers rewritten
    """
    count = 0

    def fix_name(m):
        nonlocal count
        count += 1
        return r"\mathtt{" + m.group(1).replace("_", r"\_") + "}"

    def fix_region(m):
        return _MULTI_SUBSCRIPT_NAME_RE.sub(fix_name, m.group(0))

    def fix_text(src):
        was_list = isinstance(src, list)
        text = "".join(src) if was_list else src
        new = _MATH_REGION_RE.sub(fix_region, text)
        return new.splitlines(keepends=True) if was_list else new

    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            cell["source"] = fix_text(cell.get("source", ""))
        elif cell.get("cell_type") == "code":
            for out in cell.get("outputs", []) or []:
                data = out.get("data") or {}
                for key in ("text/markdown", "text/latex"):
                    if data.get(key) is not None:
                        data[key] = fix_text(data[key])
    return count


def fix_notebook_tables(in_path: str | Path, out_path: str | Path, split_long_rows: bool = False,
                        engine: str | None = None, margin: str = "0.75in") -> tuple[Any, ...]:
    """Read the notebook at `in_path`, rewrite every ``text/markdown``/
    ``text/html`` cell output containing an HTML ``<table>`` into a LaTeX
    `tabular` block (landed in ``text/markdown`` either way, so
    nbconvert's LaTeX exporter -- which doesn't consider ``text/html`` at
    all -- actually sees it), repair any output with invalid nbformat
    JSON (see
    :func:`~kilojoule.export.sanitize_notebook_outputs`), extract markdown
    `<img src="attachment:...">` images to real files (see
    :func:`extract_cell_attachments`), convert
    `kilojoule.plotting.PropertyPlot.show()`'s captioned
    `<figure>`/`<figcaption>` output to a centered, captioned
    `\\includegraphics` (see :func:`extract_cell_figures`), optionally
    measure and split long multi-step equation rows onto multiple lines
    (see :func:`measure_latex_widths` and
    :func:`convert_notebook_long_rows`), insert blank lines before
    Markdown lists that need one for pandoc to recognize them (see
    :func:`ensure_blank_lines_before_lists`), make multi-subscript names
    like ``eta_II_DL`` in math LaTeX-safe (see
    :func:`fix_double_subscripts`), and write the result to `out_path`.

    :param split_long_rows: also measure and apply
        :func:`convert_notebook_long_rows` (Default value = False);
        requires `engine`
    :param engine: LaTeX engine to measure equation widths with, when
        `split_long_rows` (Default value = None)
    :param margin: page margin :func:`measure_latex_widths` assumes when
        measuring (Default value = "0.75in") -- should match whatever
        margin the caller will actually apply via
        :func:`~kilojoule.export.export_pdf`'s `patch_margins`
    :returns: `(n_tables_fixed, n_outputs_sanitized, n_attachments_extracted, n_figures_extracted, attachment_paths, n_rows_split, n_lists_fixed)`
        -- `attachment_paths` covers both attachments and figures, all
        needing the same cleanup
    """
    with open(in_path, encoding="utf-8") as f:
        nb = json.load(f)

    n_fixed = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for output in cell.get("outputs", []):
            data = output.get("data")
            if not data:
                continue
            # A state table (kilojoule's QuantityTable.display()) is
            # `display(HTML(...))`, registering only under `text/html` --
            # never `text/markdown` -- but `text/html` isn't even in
            # nbconvert's LaTeX-exporter display_data_priority list, so
            # it's invisible there and nbconvert falls back to
            # `text/plain` (the flat list of numbers this whole function
            # exists to avoid) unless a usable `text/markdown` (or
            # higher-priority) representation exists too. Check both
            # keys for a table (preferring `text/markdown` if both
            # happen to have one), but always land the fixed LaTeX in
            # `text/markdown` (creating it if absent) so nbconvert
            # actually picks it up.
            was_list = joined = None
            for key in ("text/markdown", "text/html"):
                src = data.get(key)
                if src is None:
                    continue
                candidate_was_list = isinstance(src, list)
                candidate = "".join(src) if candidate_was_list else src
                if "<table" in candidate:
                    was_list, joined = candidate_was_list, candidate
                    break
            if joined is None:
                continue
            fixed = fix_markdown_tables(joined)
            n_fixed += 1
            data["text/markdown"] = fixed.splitlines(keepends=True) if was_list else fixed

    n_sanitized = sanitize_notebook_outputs(nb)
    n_attachments, attachment_paths = extract_cell_attachments(nb, Path(in_path).stem)
    n_figures, figure_paths = extract_cell_figures(nb, Path(in_path).stem)
    attachment_paths = attachment_paths + figure_paths
    # Before width measurement, which compiles these same equations.
    # kilojoule's \tag numbers back to \label, so LaTeX numbers equations
    restore_footnotes(nb)  # first: a mark can come before a \tag
    share_footnotes(nb)
    restore_equation_labels(nb)
    keep_equation_text(nb)
    fix_double_subscripts(nb)
    if split_long_rows:
        requests = collect_width_measurement_requests(nb)
        row_width, widths = measure_latex_widths(requests, engine, margin=margin)
        n_rows_split = convert_notebook_long_rows(nb, widths, row_width)
    else:
        n_rows_split = 0
    number_by_first_row(nb)  # after the rows are broken: the measurements don't have the [t]
    n_lists_fixed = ensure_blank_lines_before_lists(nb)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f)

    return n_fixed, n_sanitized, n_attachments, n_figures, attachment_paths, n_rows_split, n_lists_fixed


# ---------------------------------------------------------------------------
# nbconvert --to latex, \usepackage{cancel} patch, optional \title{} override
# ---------------------------------------------------------------------------
def convert_to_latex(nbconvert_cmd: list[str], ipynb_name: str | Path, out_basename: str, show_code: bool = False,
                      capture_output: bool = True, **kwargs: Any) -> Path:
    """Convert `ipynb_name` (in the current working directory) to a
    `.tex` file via `nbconvert --to latex`.

    :param nbconvert_cmd: command prefix used to invoke nbconvert, as a
        list, e.g. ``["jupyter"]`` (-> ``jupyter nbconvert ...``) or
        ``[python_exe, "-m"]`` (-> ``python -m nbconvert ...``)
    :param ipynb_name: notebook filename, relative to the current working
        directory
    :param out_basename: base filename (no extension) for the output
        `.tex`, written to the current working directory
    :param show_code: include cell source code (Default value = False)
    :param capture_output: capture rather than let `nbconvert` print
        directly (Default value = True)
    :param **kwargs: passed through to `subprocess.run`
    :returns: `Path` to the generated `.tex` file
    :raises subprocess.CalledProcessError: if `nbconvert` exits non-zero
    """
    cmd = list(nbconvert_cmd) + ["nbconvert", "--to", "latex"]
    if not show_code:
        cmd += ["--no-input", "--no-prompt"]
    cmd += [
        "--ClearMetadataPreprocessor.enabled=True",
        "--output", out_basename,
        str(ipynb_name),
    ]
    subprocess.run(cmd, capture_output=capture_output, check=True, **kwargs)
    return Path(ipynb_name).parent / f"{out_basename}.tex"


def patch_cancel_package(tex_path: Path) -> None:
    """Add ``\\usepackage{cancel}`` (so kilojoule's ``\\cancel{}`` terms
    compile), ``\\usepackage{capt-of}`` (so :func:`html_table_to_latex`
    can caption a state table via ``\\captionof`` without it being a
    floating ``table`` environment), and ``\\usepackage[version=4]{mhchem}``
    (so ``\\ce{...}`` chemical-formula/reaction macros -- common in
    combustion problems -- compile), and ``wrapfig`` when it's installed (so a
    raw LaTeX cell's ``wrapfigure`` compiles) to a generated `.tex` file. It
    also lets a ``pmatrix`` row hold an array's values past amsmath's 10,
    and defines the ``none`` counter that pandoc 3's uncaptioned tables
    name (``\\def\\LTcaptype{none}``), which pandoc's own template defines
    but nbconvert's doesn't. Greek letters in units print too, and bold symbols in
    bold: see ``_GREEK_IN_TEXT``, :func:`_micro_signs` and ``_BOLD_IN_MATH``."""
    content = tex_path.read_text(encoding="utf-8")
    anchor = r"\usepackage{amsmath} % Equations"
    if anchor not in content:
        warnings.warn(
            "export_pdf(): could not find the expected amsmath line to "
            "patch \\usepackage{cancel}/\\usepackage{capt-of}/"
            "\\usepackage{mhchem} after -- nbconvert's LaTeX template may "
            "have changed. \\cancel{} terms (if any) will fail to "
            "compile, state table captions will fail to compile too, and "
            "so will any \\ce{...} chemical formulas."
        )
        return
    replacement = (
        anchor + "\n    " + r"\usepackage{cancel} % Strikethrough cancellation in equations"
        + "\n    " + r"\usepackage{capt-of} % \captionof{table/figure}{...} outside a float"
        + "\n    " + r"\IfFileExists{mhchem.sty}{\usepackage[version=4]{mhchem}}{} % \ce{...} chemical formulas/reactions"
        + "\n    " + r"\IfFileExists{wrapfig.sty}{\usepackage{wrapfig}}{} % wrapfigure in raw LaTeX cells"
        + "\n    " + r"\setcounter{MaxMatrixCols}{20} % an array's values in one pmatrix row (amsmath's limit is 10)"
        + "\n    " + r"\makeatletter\@ifundefined{c@none}{\newcounter{none}}{}\makeatother % pandoc 3's uncaptioned tables"
        + "\n    " + _GREEK_IN_TEXT + " % Greek letters in units"
        + "\n    " + _BOLD_IN_MATH + " % bold symbols"
    )
    content = _micro_signs(content.replace(anchor, replacement, 1))
    tex_path.write_text(content, encoding="utf-8")


def _shorten_matrices(text: str, keep: int = 4) -> tuple[str, int]:
    """`text` with each long ``pmatrix`` shortened (see
    :func:`shorten_long_matrices`), and how many were"""
    count = 0

    def shorten(m):
        nonlocal count
        body = m.group(2)
        rows = [r for r in re.split(r"\\\\", body)]
        if len(rows) == 1 or (len(rows) == 2 and not rows[1].strip()):
            cells = rows[0].split("&")
            if len(cells) <= 2 * keep + 1:
                return m.group(0)
            count += 1
            new = " & ".join(c.strip() for c in cells[:keep]) + r" & \cdots & " + " & ".join(
                c.strip() for c in cells[-keep:])
            return m.group(1) + new + m.group(3)
        rows = [r for r in rows if r.strip()]
        if len(rows) <= 2 * keep + 1 or any("&" in r for r in rows):
            return m.group(0)
        count += 1
        new = r" \\ ".join(r.strip() for r in rows[:keep]) + r" \\ \vdots \\ " + r" \\ ".join(
            r.strip() for r in rows[-keep:])
        return m.group(1) + new + m.group(3)

    text = re.sub(r"(\\begin\{pmatrix\})(.*?)(\\end\{pmatrix\})", shorten, text, flags=re.S)
    return text, count


def shorten_long_matrices(tex_path: Path, keep: int = 4) -> int:
    """Shorten each ``pmatrix`` with more than ``2*keep + 1`` values in a row (or
    rows in a column) to its first and last `keep`, around ``\\cdots`` (or
    ``\\vdots``), in a generated `.tex` file: an array of a few hundred values
    (``np.linspace``) can't be read on a page, runs past amsmath's column limit
    and can exhaust TeX's memory. The notebook and its HTML keep every value.
    Returns the number shortened."""
    content, count = _shorten_matrices(tex_path.read_text(encoding="utf-8"), keep)
    if count:
        tex_path.write_text(content, encoding="utf-8")
    return count


def _printed_rows(block):
    """How many rows an ``align`` or ``gather`` block is printed on: those of
    an ``aligned`` in a ``gather``, each of which is one step, count one by one"""
    gather = _GATHER_ENV_RE.fullmatch(block)
    if not gather:
        return len(_split_rows(_ALIGN_ENV_RE.fullmatch(block).group(1))[0])
    lines = [_NOTAG_RE.sub("", gather.group(2)[start:end]).strip() for start, end in _gather_line_spans(gather.group(2))]
    steps = [_ALIGNED_ENV_RE.fullmatch(line) for line in lines]
    return sum(len(_split_rows(step.group(1))[0]) if step else bool(line) for line, step in zip(lines, steps))


def allow_page_breaks(tex_path: Path, rows: int = 15) -> int:
    """Let an ``align`` or ``gather`` block of more than `rows` rows, such as
    a long derivation, go on over a page in a generated `.tex` file: amsmath
    keeps a block on one page, and one that's longer loses what's past the bottom. A
    short calculation still stays together, on the next page if it has to.
    Returns the number of blocks that can break."""
    content = tex_path.read_text(encoding="utf-8")
    count = 0

    def allow(m):
        nonlocal count
        if _printed_rows(m.group(0)) <= rows:
            return m.group(0)
        count += 1
        return "{\\allowdisplaybreaks[1]%\n" + m.group(0) + "}"

    content = _GATHER_ENV_RE.sub(allow, _ALIGN_ENV_RE.sub(allow, content))
    if count:
        tex_path.write_text(content, encoding="utf-8")
    return count


def patch_table_captions(tex_path: Path) -> None:
    """Re-enable normal caption rendering for :data:`_TABLE_CAPTION`
    (table) and :func:`html_figure_to_latex` (figure) captions
    specifically, in a generated `.tex` file.

    nbconvert's own LaTeX template globally blanks out *every* caption
    (``\\captionsetup{format=nocaption, ...}``) so an embedded plain image
    never shows one -- which also silently empties out our own
    ``\\captionof{table}{...}``/``\\captionof{figure}{...}`` calls, since
    `capt-of` shares the same `caption`-package machinery. Layer
    ``\\captionsetup[table]{...}``/``\\captionsetup[figure]{...}`` on top,
    scoped to just those two types, restoring normal rendering for them.
    This doesn't affect nbconvert's own plain (uncaptioned)
    ``\\includegraphics``/``\\adjustimage`` calls for any other embedded
    image -- they never invoke ``\\caption``/``\\captionof`` at all, so
    the format they'd use is moot.
    """
    content = tex_path.read_text(encoding="utf-8")
    anchor = r"\captionsetup{format=nocaption,aboveskip=0pt,belowskip=0pt}"
    if anchor not in content:
        warnings.warn(
            "export_pdf(): could not find the expected \\captionsetup "
            "line to patch a table-/figure-specific override after -- "
            "nbconvert's LaTeX template may have changed. State table "
            "and figure captions will be blank."
        )
        return
    replacement = (
        anchor + "\n    "
        + r"\captionsetup[table]{format=plain,aboveskip=6pt,belowskip=6pt}" + "\n    "
        + r"\captionsetup[figure]{format=plain,aboveskip=6pt,belowskip=6pt}"
    )
    tex_path.write_text(content.replace(anchor, replacement, 1), encoding="utf-8")


def patch_title(tex_path: Path, title: str) -> None:
    """Override the `\\title{}` in a generated `.tex` file."""
    content = tex_path.read_text(encoding="utf-8")
    escaped = escape_latex(title)
    content = re.sub(r"\\title\{.*?\}", r"\\title{%s}" % escaped, content, count=1)
    tex_path.write_text(content, encoding="utf-8")


def remove_title_block(tex_path: Path) -> None:
    """Remove the ``\\maketitle`` call from a generated `.tex` file, so the
    PDF doesn't open with nbconvert's generic title page (the notebook's
    filename as a title, and the compile date via LaTeX's default
    ``\\date{\\today}``)."""
    content = tex_path.read_text(encoding="utf-8")
    new_content = content.replace("\\maketitle\n", "", 1)
    if new_content == content:
        new_content = content.replace("\\maketitle", "", 1)
    if new_content == content:
        warnings.warn(
            "export_pdf(): could not find \\maketitle to remove -- "
            "nbconvert's LaTeX template may have changed. The PDF will "
            "still show the generic title/date."
        )
        return
    tex_path.write_text(new_content, encoding="utf-8")


def patch_margins(tex_path: Path, margin: str = "0.75in") -> None:
    """Replace the generated `.tex` file's page margins (nbconvert's
    default ``\\geometry{...}`` call, normally 1in on every side) with
    `margin` on every side."""
    content = tex_path.read_text(encoding="utf-8")
    new_content, n = re.subn(
        r"\\geometry\{[^}]*\}",
        r"\\geometry{verbose,tmargin=%s,bmargin=%s,lmargin=%s,rmargin=%s}"
        % (margin, margin, margin, margin),
        content,
        count=1,
    )
    if n == 0:
        warnings.warn(
            "export_pdf(): could not find the expected \\geometry{...} "
            "call to patch margins on -- nbconvert's LaTeX template may "
            "have changed. Margins will be left at their default."
        )
        return
    tex_path.write_text(new_content, encoding="utf-8")


# Fields allowed in header/footer text. `{}` keeps the space after
# `\thepage`; `\pageref*` is hyperref's unlinked form (nbconvert's template
# colors links, which would color the page count).
_PAGE_FIELD_RE = re.compile(r"(\{page\}|\{pages\})")
_PAGE_FIELDS = {"{page}": r"\thepage{}", "{pages}": r"\pageref*{LastPage}"}


def header_footer_text_to_latex(text: str) -> str:
    """LaTeX for one header/footer slot: `text` escaped as plain text, except
    ``{page}`` becomes the page number and ``{pages}`` the number of pages."""
    parts = _PAGE_FIELD_RE.split(str(text))
    return "".join(
        _PAGE_FIELDS[part]
        if i % 2
        else _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_MAP[m.group(1)], part)
        for i, part in enumerate(parts)
    )


def patch_header_footer(tex_path: Path, header: tuple[str, str, str] = ("", "", ""),
                        footer: tuple[str, str, str] = ("", "", "")) -> None:
    """Put text in the page header and footer of a generated `.tex` file,
    using the ``fancyhdr`` package.

    `header` and `footer` are each ``(left, center, right)`` plain text (see
    :func:`header_footer_text_to_latex`). Empty slots stay blank, and no
    rule is drawn under the header or over the footer. The header goes in
    the top margin, 12pt above the text, so it fits in a 0.75in margin.
    """
    content = tex_path.read_text(encoding="utf-8")
    anchor = r"\begin{document}"
    if anchor not in content:
        warnings.warn(
            "export_pdf(): could not find \\begin{document} to add the "
            "header/footer before -- nbconvert's LaTeX template may have "
            "changed. The PDF will have no header or footer text."
        )
        return
    texts = [str(t or "") for t in (*header, *footer)]
    lines = [
        "% Page header and footer (export_pdf header_*/footer_* options)",
        r"\usepackage{fancyhdr}",
    ]
    if any("{pages}" in t for t in texts):
        lines.append(r"\usepackage{lastpage}")
    lines += [
        r"\geometry{headheight=14pt,headsep=12pt}",
        r"\pagestyle{fancy}",
        r"\fancyhf{}",
    ]
    for command, slots in (("fancyhead", texts[:3]), ("fancyfoot", texts[3:])):
        for position, text in zip("LCR", slots):
            if text:
                lines.append(
                    "\\%s[%s]{%s}" % (command, position, header_footer_text_to_latex(text))
                )
    lines += [r"\renewcommand{\headrulewidth}{0pt}", r"\renewcommand{\footrulewidth}{0pt}"]
    block = "\n".join("    " + line for line in lines)
    content = content.replace(anchor, block + "\n\n" + anchor, 1)
    tex_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Convert a sequentially-lettered/numbered itemize (the only way to write
# one in Markdown, which has no such list-marker syntax) into a proper
# LaTeX enumerate
# ---------------------------------------------------------------------------
_ITEMIZE_RE = re.compile(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", re.DOTALL)
_LETTER_LABEL_RE = re.compile(r"^\(([a-zA-Z])\)\s*")
_NUMBER_LABEL_RE = re.compile(r"^(\d+)[.)]\s*")

# pandoc's own `fancy_lists` extension recognizes "(a)"/"(b)"/... (or
# "1)"/"2)"/...) at the start of a bullet item's text as an ordered-list
# marker in its own right -- but, since it's nested one level inside the
# actual bullet item, emits it as a whole separate one-item `enumerate`
# per bullet rather than a single flat list across all of them. Each
# mini-enumerate sets its own \labelenumi once (redundantly, every time,
# to the same definition) and its own \setcounter (omitted -- defaulting
# to 0, i.e. "a"/"1" -- only for the very first one).
_NESTED_LETTER_ITEM_RE = re.compile(
    r"\\item\s*\\begin\{enumerate\}\s*"
    r"\\def\\labelenumi\{\(\\alph\{enumi\}\)\}\s*"
    r"(?:\\setcounter\{enumi\}\{(\d+)\}\s*)?"
    r"\\tightlist\s*\\item\s*(.*?)\\end\{enumerate\}\s*",
    re.DOTALL,
)
_NESTED_NUMBER_ITEM_RE = re.compile(
    r"\\item\s*\\begin\{enumerate\}\s*"
    r"\\def\\labelenumi\{\\arabic\{enumi\}[.)]\}\s*"
    r"(?:\\setcounter\{enumi\}\{(\d+)\}\s*)?"
    r"\\tightlist\s*\\item\s*(.*?)\\end\{enumerate\}\s*",
    re.DOTALL,
)


def _label_sequence_kind(labels):
    """'alph' if `labels` is exactly a, b, c, ... in order; 'arabic' if
    exactly 1, 2, 3, ... in order; else None."""
    if not labels:
        return None
    if [l.lower() for l in labels] == [chr(ord("a") + i) for i in range(len(labels))]:
        return "alph"
    try:
        if [int(l) for l in labels] == list(range(1, len(labels) + 1)):
            return "arabic"
    except ValueError:
        pass
    return None


def _try_nested_lettered_list(body, item_re, label_opt):
    """Try collapsing pandoc's nested one-item-per-`\\item` `enumerate`
    pattern (see :data:`_NESTED_LETTER_ITEM_RE`) into one flat
    ``enumerate``, verifying every item's own counter is exactly
    0, 1, 2, ... in order (the omitted-``\\setcounter`` first item counts
    as 0) -- i.e. that pandoc really did parse a strictly sequential
    ``(a)``/``(b)``/... (or ``1)``/``2)``/...), not e.g. ``(a)``, ``(c)``.

    :returns: the replacement ``enumerate`` text, or `None` if `body`
        doesn't consist entirely of this nested pattern in sequence
    """
    matches = list(item_re.finditer(body))
    if not matches:
        return None
    # The outer itemize's own \tightlist (pandoc emits it once, right
    # after \begin{itemize}, whenever the source list had no blank lines
    # between items) precedes the first \item and isn't part of any
    # per-item match -- strip exactly that one occurrence before checking
    # whether anything else in body was left over unmatched.
    remainder = item_re.sub("", body, count=len(matches)).replace(r"\tightlist", "", 1)
    if remainder.strip():
        return None  # something in body wasn't one of these nested items
    for expected, m in enumerate(matches):
        counter_str = m.group(1)
        counter = int(counter_str) if counter_str is not None else 0
        if counter != expected:
            return None  # not sequential -- leave it alone
    lines = [r"\begin{enumerate}[label=%s]" % label_opt, r"\tightlist"]
    for m in matches:
        lines.append("\\item\n  " + m.group(2).strip())
    lines.append(r"\end{enumerate}")
    return "\n".join(lines)


def convert_lettered_lists(tex_path: Path) -> int:
    """Convert an ``itemize`` block whose items all start with a strictly
    sequential ``(a)``/``(b)``/``(c)...`` or ``1)``/``2)``/``3)...`` label
    into a proper LaTeX ``enumerate`` (via `enumitem`'s ``label=`` option),
    stripping the now-redundant literal label text from each item.

    Markdown has no lettered/numbered-list marker syntax of its own, so
    the only way to write one is a plain ``-`` bullet list with the label
    typed into each item's text by hand. Depending on the pandoc version/
    configuration, that label is either left as plain text pandoc has no
    way to tell apart from an itemize item's actual content (rendering as
    a bullet *and* a redundant literal "(a)"), or -- if pandoc's own
    `fancy_lists` extension recognizes it as an ordered-list marker in its
    own right -- turned into an unwanted one-item `enumerate` nested
    inside each outer bullet item (see
    :func:`_try_nested_lettered_list`); both are handled here.

    :returns: number of lists converted
    """
    content = tex_path.read_text(encoding="utf-8")
    n_converted = 0

    def _replace(m):
        nonlocal n_converted
        body = m.group(1)

        nested = _try_nested_lettered_list(body, _NESTED_LETTER_ITEM_RE, r"(\alph*)")
        if nested is None:
            nested = _try_nested_lettered_list(body, _NESTED_NUMBER_ITEM_RE, r"\arabic*)")
        if nested is not None:
            n_converted += 1
            return nested

        parts = re.split(r"\\item\s*", body)
        preamble, item_texts = parts[0], parts[1:]
        if not item_texts:
            return m.group(0)
        labels, contents = [], []
        for text in item_texts:
            stripped = text.strip()
            lm = _LETTER_LABEL_RE.match(stripped)
            nm = _NUMBER_LABEL_RE.match(stripped)
            if lm:
                labels.append(lm.group(1))
                contents.append(stripped[lm.end():])
            elif nm:
                labels.append(nm.group(1))
                contents.append(stripped[nm.end():])
            else:
                return m.group(0)  # not every item is labeled -- leave as itemize
        kind = _label_sequence_kind(labels)
        if kind is None:
            return m.group(0)
        n_converted += 1
        label_opt = r"(\alph*)" if kind == "alph" else r"\arabic*)"
        lines = [r"\begin{enumerate}[label=%s]" % label_opt]
        if r"\tightlist" in preamble:
            lines.append(r"\tightlist")
        for c in contents:
            lines.append("\\item\n  " + c.strip())
        lines.append(r"\end{enumerate}")
        return "\n".join(lines)

    new_content = _ITEMIZE_RE.sub(_replace, content)
    if n_converted:
        tex_path.write_text(new_content, encoding="utf-8")
    return n_converted


# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------
def pick_latex_engine(engine: str | None = None) -> str:
    """Resolve which LaTeX engine executable :func:`compile_latex` should
    use.

    :param engine: force a specific engine (e.g. ``"pdflatex"``); verified
        to be on `PATH`. If None, the first of :data:`LATEX_ENGINES` found
        on `PATH` is used.
    :returns: the engine name (also its executable name), e.g. `"lualatex"`
    :raises RuntimeError: if `engine` is given and not found on `PATH`, or
        if none of :data:`LATEX_ENGINES` is found on `PATH`
    """
    if engine is not None:
        if shutil.which(engine) is None:
            raise RuntimeError(
                f"export_pdf(engine={engine!r}) requires `{engine}` on "
                "PATH (MiKTeX or TeX Live)."
            )
        return engine
    for candidate in LATEX_ENGINES:
        if shutil.which(candidate) is not None:
            return candidate
    raise RuntimeError(
        "export_pdf() requires one of " + ", ".join(LATEX_ENGINES) +
        " on PATH (MiKTeX or TeX Live) -- none found. Install a TeX "
        "distribution, or pass engine=... to name one explicitly."
    )


def find_pandoc() -> str:
    """Make sure nbconvert will find pandoc, which turns the notebook's
    Markdown into LaTeX: the one on `PATH`, else the one the
    ``pypandoc_binary`` package carries, whose folder is added to `PATH`

    :returns: its path
    :raises RuntimeError: if there's neither
    """
    found = shutil.which("pandoc")
    if found:
        return found
    try:
        import pypandoc

        path = Path(pypandoc.get_pandoc_path())
        folder = str(path.parent)
    except (ImportError, OSError):
        folder = None
    if folder and shutil.which("pandoc", path=folder):
        os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), folder])
        return shutil.which("pandoc")
    raise RuntimeError("export_pdf() needs pandoc, and there's none on PATH. Install it from pandoc.org, or "
                       "with Python's packages: pypandoc_binary.")


def compile_latex(tex_path: Path, engine: str = "xelatex", passes: int = 2) -> Path:
    """Compile `tex_path` with `engine` (`xelatex`, `lualatex`, or
    `pdflatex` -- see :func:`pick_latex_engine` to auto-detect which is
    available), run `passes` times (needed to resolve cross-references).

    :raises RuntimeError: if `engine` isn't on `PATH`, or if any pass
        reports a LaTeX error (message includes the offending ``! ...``
        line(s) and a pointer to the full `.log`)
    """
    # a style's "#RRGGBB" color, which the notebook's engines read as it
    # is, in LaTeX's spelling (kilojoule.styles.for_latex)
    from ..styles import for_latex

    source = tex_path.read_text(encoding="utf-8")
    if for_latex(source) != source:
        tex_path.write_text(for_latex(source), encoding="utf-8")
    for i in range(passes):
        try:
            result = subprocess.run(
                [engine, "-interaction=nonstopmode", tex_path.name],
                cwd=tex_path.parent,
                capture_output=True, text=True,
                # xelatex/lualatex/pdflatex write UTF-8 (unit symbols like
                # deg, math glyphs from kilojoule's LaTeX output, etc.) to
                # their console log regardless of platform. Without an
                # explicit encoding, Windows decodes subprocess text output
                # with the console's ANSI codepage (e.g. cp1252), which
                # can't represent most of that and raises
                # UnicodeDecodeError inside subprocess's own reader thread
                # -- silently turning result.stdout/stderr into None rather
                # than raising here, so this pass fails much more
                # confusingly, in "log = result.stdout + result.stderr"
                # below. errors="replace" keeps the log readable even if
                # a byte is genuinely undecodable.
                encoding="utf-8", errors="replace",
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                f"export_pdf() requires `{engine}` on PATH (MiKTeX or TeX "
                "Live, with the cancel/booktabs/longtable/array/graphicx "
                "packages) -- see tools/pdf_export/README.md for setup."
            ) from e
        log = result.stdout + result.stderr
        if re.search(r"^! ", log, re.MULTILINE):
            errors = "\n".join(l for l in log.splitlines() if l.startswith("!"))
            raise RuntimeError(
                f"{engine} pass {i + 1} reported errors:\n{errors}\n\n"
                f"Full log: {tex_path.with_suffix('.log')}"
            )
    return tex_path.with_suffix(".pdf")


def cleanup_files(tex_path: Path, *extra_paths: str) -> None:
    """Delete the `.tex`, its `.aux`/`.log`/`.out`/`.toc` build files, and
    any `extra_paths` (e.g. the table-fixed intermediate `.ipynb`)."""
    for ext in (".tex", ".aux", ".log", ".out", ".toc"):
        p = tex_path.with_suffix(ext)
        if p.exists():
            p.unlink()
    for p in extra_paths:
        Path(p).unlink(missing_ok=True)
