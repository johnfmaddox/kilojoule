# -*- coding: utf-8 -*-
"""Tests for kilojoule.export's notebook-repair helpers used by both
export_html() and export_pdf() before handing a notebook to nbconvert."""

import base64
import json
import subprocess
import warnings
from pathlib import Path

import pytest

import kilojoule.export as export_mod
from kilojoule.export import _pdf as pdfx
from kilojoule.export import (
    _decoded_len,
    _looks_like_valid_asset,
    resolve_cell_attachments,
    sanitize_notebook_outputs,
)

_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")
_BOGUS_B64 = base64.b64encode(b"not a real png").decode("ascii")


def _nb_with_output(output):
    return {"cells": [{"cell_type": "code", "outputs": [output]}]}


def test_sanitize_discards_stray_key_with_no_nested_counterpart():
    """This function's whole target is a mimetype duplicated between `data`
    and a stray top-level key -- a stray key with no matching entry already
    under `data` has nothing to disambiguate against, so it is discarded
    rather than promoted into `data` unchecked."""
    nb = _nb_with_output(
        {
            "output_type": "display_data",
            "data": {"text/plain": "x"},
            "metadata": {},
            "image/png": _PNG_B64,
        }
    )
    n_fixed = sanitize_notebook_outputs(nb)
    output = nb["cells"][0]["outputs"][0]
    assert n_fixed == 1
    assert "image/png" not in output  # stray key gone
    assert "image/png" not in output["data"]  # and not promoted either
    assert set(output) == {"output_type", "data", "metadata"}


def test_sanitize_prefers_genuine_asset_over_corrupted_placeholder():
    """When the nested `data` copy and the stray top-level copy disagree,
    the one that actually decodes to a real PNG wins, regardless of which
    slot it started in."""
    nb = _nb_with_output(
        {
            "output_type": "display_data",
            "data": {"image/png": "deadbeef"},  # corrupted placeholder
            "metadata": {},
            "image/png": _PNG_B64,  # genuine payload, misplaced
        }
    )
    sanitize_notebook_outputs(nb)
    assert nb["cells"][0]["outputs"][0]["data"]["image/png"] == _PNG_B64


def test_sanitize_keeps_nested_copy_when_it_is_already_the_genuine_one():
    nb = _nb_with_output(
        {
            "output_type": "display_data",
            "data": {"image/png": _PNG_B64},
            "metadata": {},
            "image/png": "deadbeef",  # the corrupted one this time
        }
    )
    sanitize_notebook_outputs(nb)
    assert nb["cells"][0]["outputs"][0]["data"]["image/png"] == _PNG_B64


def test_sanitize_ignores_valid_outputs():
    nb = _nb_with_output(
        {"output_type": "display_data", "data": {"text/plain": "x"}, "metadata": {}}
    )
    assert sanitize_notebook_outputs(nb) == 0


def test_sanitize_ignores_unknown_output_type():
    """An output_type not in the schema map (e.g. a future nbformat
    addition) is left alone rather than guessed at."""
    nb = _nb_with_output({"output_type": "some_future_type", "extra": 1})
    assert sanitize_notebook_outputs(nb) == 0
    assert nb["cells"][0]["outputs"][0]["extra"] == 1


def test_looks_like_valid_asset_checks_png_magic_bytes():
    assert _looks_like_valid_asset("image/png", _PNG_B64) is True
    assert _looks_like_valid_asset("image/png", _BOGUS_B64) is False


def test_looks_like_valid_asset_trusts_unverifiable_mimetypes():
    # Valid base64, but for a mimetype with no known magic-byte signature --
    # nothing to check it against, so it's assumed plausible.
    b64 = base64.b64encode(b"hello world").decode("ascii")
    assert _looks_like_valid_asset("text/plain", b64) is True


def test_looks_like_valid_asset_rejects_non_base64_string():
    assert _looks_like_valid_asset("image/png", "not base64 at all!!") is False


def test_decoded_len_prefers_decoded_byte_length():
    assert _decoded_len(_PNG_B64) == len(_PNG_BYTES)
    # non-base64 text falls back to raw string length
    assert _decoded_len("not base64 at all!!") == len("not base64 at all!!")


def test_resolve_cell_attachments_rewrites_img_src_to_data_uri():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": '<img src="attachment:pic.png" style="max-width:100%">',
                "attachments": {"pic.png": {"image/png": _PNG_B64}},
            }
        ]
    }
    n_fixed = resolve_cell_attachments(nb)
    assert n_fixed == 1
    new_source = nb["cells"][0]["source"]
    assert f"data:image/png;base64,{_PNG_B64}" in new_source
    # trailing attributes on the tag are preserved
    assert 'style="max-width:100%"' in new_source


def test_resolve_cell_attachments_leaves_unmatched_reference_alone():
    original = '<img src="attachment:missing.png">'
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": original, "attachments": {}}
        ]
    }
    assert resolve_cell_attachments(nb) == 0
    assert nb["cells"][0]["source"] == original


def test_resolve_cell_attachments_skips_cells_without_attachments():
    nb = {"cells": [{"cell_type": "code", "source": "x = 1"}]}
    assert resolve_cell_attachments(nb) == 0


# ---------------------------------------------------------------------------
# export_html()/export_pdf(): the "N issue(s) auto-repaired" warnings are
# shown only with verbose=, since the repairs are complete and a caller
# doesn't need to hear of them. (The repairs themselves are tested above.)
# ---------------------------------------------------------------------------
def _notebook_with_fixable_issues():
    return {
        "cells": [
            {
                "cell_type": "code",
                "outputs": [
                    {
                        "output_type": "display_data",
                        "data": {"text/plain": "x"},
                        "metadata": {},
                        "image/png": _PNG_B64,  # stray top-level key
                    }
                ],
            },
            {
                "cell_type": "markdown",
                "source": '<img src="attachment:pic.png">',
                "attachments": {"pic.png": {"image/png": _PNG_B64}},
            },
        ]
    }


def _assert_no_or_all_autofix_warnings(records, expect_present, *phrases):
    messages = [str(r.message) for r in records]
    for phrase in phrases:
        found = any(phrase in m for m in messages)
        assert found is expect_present, (
            f"expected warning containing {phrase!r} to be "
            f"{'present' if expect_present else 'absent'}, messages were: {messages}"
        )


def test_export_html_verbose_gates_autofix_warnings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text(json.dumps(_notebook_with_fixable_issues()), encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_mod.export_html(filename=str(nb_path), verbose=False)
    _assert_no_or_all_autofix_warnings(rec, False, "corrupted cell", "attachment:")

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_mod.export_html(filename=str(nb_path), verbose=True)
    _assert_no_or_all_autofix_warnings(rec, True, "corrupted cell", "attachment:")



def test_get_notebook_path_reads_kilojoule_notebook(monkeypatch):
    # set by kilojoule's headless runs (build --execute) for the kernel
    monkeypatch.setenv("KILOJOULE_NOTEBOOK", "course/hw/nb.ipynb")
    assert export_mod.get_notebook_path() == Path("course/hw/nb.ipynb")
    assert export_mod.get_notebook_path("other.ipynb") == Path("other.ipynb")


def test_export_html_works_from_another_folder(tmp_path, monkeypatch):
    # it opens the notebook, and nbconvert writes the HTML, in the notebook's folder
    folder = tmp_path / "Problem" / "Solution"
    folder.mkdir(parents=True)
    nb_path = folder / "nb-Solution.ipynb"
    nb_path.write_text(json.dumps(_notebook_with_fixable_issues()), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append((cmd, Path.cwd())))
    export_mod.export_html(filename=str(nb_path.relative_to(tmp_path)))
    (cmd, cwd), = calls
    assert cwd == folder and cmd[-1] == "nb-Solution.export-sanitized.ipynb"
    assert Path.cwd() == tmp_path  # and comes back

def test_export_pdf_leaves_out_the_worksheets_statement_layout(tmp_path, monkeypatch):
    # a raw LaTeX cell in the Given is the worksheet's statement: the PDF has the notebook's
    monkeypatch.chdir(tmp_path)
    nb = {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": "# Pump"},
        {"cell_type": "markdown", "metadata": {}, "source": "## Given\nWater is pumped."},
        {"cell_type": "raw", "metadata": {"format": "text/latex"}, "source": "Laid out by hand."},
        {"cell_type": "markdown", "metadata": {}, "source": "## Solution"},
        {"cell_type": "raw", "metadata": {"format": "text/latex"}, "source": "\\newpage"},
    ], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text(json.dumps(nb), encoding="utf-8")
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    seen = []

    def fake_fix(in_path, out_path, **kwargs):
        seen.append(json.loads(Path(in_path).read_text(encoding="utf-8")))
        Path(out_path).write_text("{}", encoding="utf-8")
        return (0, 0, 0, 0, [], 0, 0)

    monkeypatch.setattr(pdfx, "fix_notebook_tables", fake_fix)
    export_mod.export_pdf(filename=str(nb_path))
    sources = [c["source"] for c in seen[0]["cells"]]
    assert sources[2] == "" and sources[4] == "\\newpage" and len(sources) == 5
    assert not (tmp_path / "nb.pdf-export-source.ipynb").exists()


def test_export_pdf_builds_under_a_short_name_without_spaces(tmp_path, monkeypatch):
    # nbconvert's \adjustimage can't include a plot from a path with spaces, and a
    # long name used twice in each image's path can pass Windows' 260 characters
    monkeypatch.chdir(tmp_path)
    nb_path = tmp_path / "Ex1 Coffee in a Mug.ipynb"
    nb_path.write_text("{}", encoding="utf-8")
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    names = []

    def fake_convert(cmd, ipynb_name, out_basename, **k):
        names.append(out_basename)
        tex_path = Path(ipynb_name).parent / f"{out_basename}.tex"
        tex_path.write_text("dummy", encoding="utf-8")
        return tex_path

    monkeypatch.setattr(pdfx, "convert_to_latex", fake_convert)
    export_mod.export_pdf(filename=str(nb_path))
    (name,) = names
    assert name.startswith("kj-pdf-") and len(name) == 15
    export_mod.export_pdf(filename=str(nb_path))
    assert names == [name, name]  # the same each time
    assert (tmp_path / "Ex1 Coffee in a Mug.pdf").exists()


def _patch_export_pdf_internals(monkeypatch, tmp_path, n_sanitized, n_attachments, n_lists_fixed):
    def fake_fix_notebook_tables(in_path, out_path, **kwargs):
        Path(out_path).write_text("{}", encoding="utf-8")
        return (0, n_sanitized, n_attachments, 0, [], 0, n_lists_fixed)

    # Like the real ones: paths relative to the working folder.
    def fake_convert_to_latex(cmd, ipynb_name, out_basename, **k):
        tex_path = Path(ipynb_name).parent / f"{out_basename}.tex"
        tex_path.write_text("dummy", encoding="utf-8")
        return tex_path

    def fake_compile_latex(tex_path, **k):
        pdf_path = tex_path.with_suffix(".pdf")
        pdf_path.write_text(f"PDF built in {Path.cwd()}", encoding="utf-8")
        return pdf_path

    monkeypatch.setattr(pdfx, "pick_latex_engine", lambda engine=None: "xelatex")
    monkeypatch.setattr(pdfx, "fix_notebook_tables", fake_fix_notebook_tables)
    monkeypatch.setattr(pdfx, "convert_to_latex", fake_convert_to_latex)
    for name in (
        "patch_cancel_package", "patch_table_captions", "patch_margins",
        "remove_title_block", "convert_lettered_lists",
    ):
        monkeypatch.setattr(pdfx, name, lambda *a, **k: None)
    monkeypatch.setattr(pdfx, "compile_latex", fake_compile_latex)
    monkeypatch.setattr(pdfx, "cleanup_files", lambda *a, **k: None)


def test_export_pdf_verbose_gates_autofix_warnings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text("{}", encoding="utf-8")
    _patch_export_pdf_internals(monkeypatch, tmp_path, n_sanitized=2, n_attachments=1, n_lists_fixed=1)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_mod.export_pdf(filename=str(nb_path), verbose=False)
    _assert_no_or_all_autofix_warnings(
        rec, False, "corrupted cell", "attachment:", "Markdown list"
    )

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_mod.export_pdf(filename=str(nb_path), verbose=True)
    _assert_no_or_all_autofix_warnings(
        rec, True, "corrupted cell", "attachment:", "Markdown list"
    )


def test_export_pdf_no_warnings_at_all_when_nothing_needed_fixing(tmp_path, monkeypatch):
    """verbose=True shouldn't manufacture warnings that don't apply."""
    monkeypatch.chdir(tmp_path)
    nb_path = tmp_path / "nb.ipynb"
    nb_path.write_text("{}", encoding="utf-8")
    _patch_export_pdf_internals(monkeypatch, tmp_path, n_sanitized=0, n_attachments=0, n_lists_fixed=0)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_mod.export_pdf(filename=str(nb_path), verbose=True)
    assert len(rec) == 0


# ---------------------------------------------------------------------------
# export_pdf(): which notebook, where it is built, and where the PDF goes
# ---------------------------------------------------------------------------
def _notebook_in(folder, name="nb.ipynb"):
    folder.mkdir(parents=True, exist_ok=True)
    nb_path = folder / name
    nb_path.write_text("{}", encoding="utf-8")
    return nb_path


def _export_pdf_quietly(monkeypatch, tmp_path, **kwargs):
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    export_mod.export_pdf(**kwargs)


def _record_header_footer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        pdfx, "patch_header_footer", lambda tex, header, footer: calls.append((header, footer))
    )
    return calls


def test_export_pdf_default_header_footer_leaves_page_style_alone(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    calls = _record_header_footer(monkeypatch)
    export_mod.export_pdf(filename=str(nb_path))
    assert calls == []


def test_export_pdf_passes_header_footer_text_through(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    calls = _record_header_footer(monkeypatch)
    export_mod.export_pdf(
        filename=str(nb_path),
        header_left="Jane Doe",
        header_right="ME 321 Final Exam",
        footer_right="Page {page} of {pages}",
    )
    assert calls == [
        (("Jane Doe", "", "ME 321 Final Exam"), ("", "{page}", "Page {page} of {pages}"))
    ]


def test_export_pdf_empty_footer_center_removes_page_number(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)
    calls = _record_header_footer(monkeypatch)
    export_mod.export_pdf(filename=str(nb_path), footer_center="")
    assert calls == [(("", "", ""), ("", "", ""))]


def test_export_pdf_without_filename_exports_detected_notebook(tmp_path, monkeypatch):
    # CoCalc's detected path is relative to the home folder, not the working
    # folder; the kernel runs in the notebook's folder, so only the name counts.
    _notebook_in(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        export_mod, "get_notebook_path", lambda filename=None: Path("course/hw/nb.ipynb")
    )
    _export_pdf_quietly(monkeypatch, tmp_path)
    assert (tmp_path / "nb.pdf").exists()


def test_export_pdf_filename_elsewhere_builds_there_and_writes_pdf_beside_it(
    tmp_path, monkeypatch
):
    nb_path = _notebook_in(tmp_path / "submissions")
    monkeypatch.chdir(tmp_path)
    _export_pdf_quietly(monkeypatch, tmp_path, filename=str(nb_path))
    pdf = tmp_path / "submissions" / "nb.pdf"
    assert pdf.read_text(encoding="utf-8") == f"PDF built in {tmp_path / 'submissions'}"
    assert Path.cwd() == tmp_path


def test_export_pdf_output_file_path_creates_missing_folders(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path / "submissions")
    monkeypatch.chdir(tmp_path)
    _export_pdf_quietly(
        monkeypatch, tmp_path, filename=nb_path, output="Graded/Doe, Jane.pdf"
    )
    assert (tmp_path / "Graded" / "Doe, Jane.pdf").exists()
    assert not (tmp_path / "submissions" / "nb.pdf").exists()


def test_export_pdf_output_existing_folder_uses_notebook_name(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path / "submissions")
    (tmp_path / "To_Grade").mkdir()
    monkeypatch.chdir(tmp_path)
    _export_pdf_quietly(monkeypatch, tmp_path, filename=nb_path, output=tmp_path / "To_Grade")
    assert (tmp_path / "To_Grade" / "nb.pdf").exists()


def test_export_pdf_leaves_existing_pdf_beside_notebook_alone(tmp_path, monkeypatch):
    nb_path = _notebook_in(tmp_path / "submissions")
    own_pdf = tmp_path / "submissions" / "nb.pdf"
    own_pdf.write_text("submitted by the student", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _export_pdf_quietly(monkeypatch, tmp_path, filename=nb_path, output="Graded/nb.pdf")
    assert own_pdf.read_text(encoding="utf-8") == "submitted by the student"
    assert (tmp_path / "Graded" / "nb.pdf").exists()


def test_export_pdf_failed_compile_restores_folder_and_keeps_old_output(
    tmp_path, monkeypatch
):
    nb_path = _notebook_in(tmp_path / "submissions")
    old_output = tmp_path / "nb.pdf"
    old_output.write_text("previous export", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _patch_export_pdf_internals(monkeypatch, tmp_path, 0, 0, 0)

    def failing_compile(tex_path, **k):
        raise RuntimeError("xelatex pass 1 reported errors")

    monkeypatch.setattr(pdfx, "compile_latex", failing_compile)
    try:
        export_mod.export_pdf(filename=nb_path, output=old_output)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected the compile error to propagate")
    assert Path.cwd() == tmp_path
    assert old_output.read_text(encoding="utf-8") == "previous export"


# ---------------------------------------------------------- tables in text

_TABLE = '<table border="1">\n  <caption>State Properties</caption>\n  <tr><td>573.2</td></tr>\n</table>'


@pytest.mark.parametrize("text, says", [
    (f"Fixing state $1$ {_TABLE}\n", f"Fixing state $1$\n\n{_TABLE}\n"),
    (f"**Fixing**\n{_TABLE}\nNot found", f"**Fixing**\n\n{_TABLE}\n\nNot found"),
    (f"a {_TABLE} b {_TABLE}", f"a\n\n{_TABLE}\n\nb\n\n{_TABLE}"),
    (f"a\n\n{_TABLE}\n\nb", None),
    (_TABLE, None),
    (f"> a {_TABLE}", None),
    (f"- a {_TABLE}", None),
    ("no table", None),
])
def test_a_table_in_text_has_blank_lines_around_it(text, says):
    nb = {"cells": [{"outputs": [{"data": {"text/markdown": text}}, {"data": {"text/markdown": [text]}}]},
                    {"cell_type": "markdown", "source": text}]}
    assert export_mod.separate_tables(nb) == (0 if says is None else 2)
    one, lines = (output["data"]["text/markdown"] for output in nb["cells"][0]["outputs"])
    assert one == "".join(lines) == (says or text) and nb["cells"][1]["source"] == text


def test_the_row_fix_reports_is_a_table_in_a_web_page(tmp_path):
    import nbformat

    path = tmp_path / "a.ipynb"
    output = nbformat.v4.new_output("display_data", data={"text/markdown": f"Fixing state $1$ {_TABLE}\n"})
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("pass", outputs=[output])]), path)
    before = path.read_bytes()
    export_mod.export_html(filename=str(path))
    page = path.with_suffix(".html").read_text(encoding="utf-8")
    body = page[page.index("Fixing state"):]
    assert "573.2" in body[body.index("<table"):body.index("</table>")] and path.read_bytes() == before
