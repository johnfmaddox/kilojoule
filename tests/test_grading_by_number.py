"""Grading numbered copies without names (roadmap feature 20, step 10,
D122): the covers list, notebooks with the name replaced by the copy
number, and linking the scores back to the names"""

import csv
import json
import random
from pathlib import Path

import pytest

pypdf = pytest.importorskip("pypdf")
openpyxl = pytest.importorskip("openpyxl")

from kilojoule.assignments import copy_numbers  # noqa: E402
from kilojoule.rubric import (anonymized_notebook, combine_handwork, fill_rubrics, link_scores,  # noqa: E402
                              read_covers, write_score_sheet)
from kilojoule.rubric.__main__ import main  # noqa: E402
from test_grading import RUBRIC  # noqa: E402
from test_score_sheet import _set  # noqa: E402

A, B, C = copy_numbers(3, rng=random.Random(11))


def _covers(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["copy", "name"])
        writer.writerows(rows)
    return path


# ------------------------------------------------------------ the covers list


def test_the_covers_list(tmp_path):
    path = _covers(tmp_path / "covers.csv", [(A, "Doe, Jane"), (B, "Roe, Rick"), ("", "")])
    assert read_covers(path) == {A: "Doe, Jane", B: "Roe, Rick"}


def test_the_covers_list_is_checked(tmp_path):
    wrong = A[:4] + str((int(A[4]) + 1) % 10)
    path = _covers(tmp_path / "covers.csv", [(A, "Doe, Jane"), (A, "Roe, Rick"), (wrong, "Poe, Ann"),
                                             (B, "doe, jane"), (C, "")])
    with pytest.raises(ValueError) as e:
        read_covers(path)
    message = str(e.value)
    assert f"copy {A} is listed twice" in message and f"'{wrong}' isn't a copy number" in message
    assert f"doe, jane has copy {A} already" in message and f"copy {C} has no name" in message


def test_before_the_names_are_typed_in_the_copies_are_still_listed(tmp_path):
    path = _covers(tmp_path / "covers.csv", [(A, ""), (B, "")])
    assert read_covers(path, require_names=False) == {A: "", B: ""}


# ------------------------------------------------------------ notebooks


def _nb():
    return {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Exam 2, Problem 1\n", "Janet Doe's answers"]},
        {"cell_type": "code", "metadata": {}, "execution_count": 1,
         "source": ["Name = 'Janet Doe'\n", "name_and_date(Name)"],
         "outputs": [{"output_type": "display_data", "metadata": {},
                      "data": {"text/markdown": "Janet Doe", "text/plain": "<IPython.core.display.Markdown>",
                               "image/png": "SmFuZSBEb2U="}}]},
        {"cell_type": "code", "metadata": {}, "execution_count": 2, "source": ["print('by J. Doe')"],
         "outputs": [{"output_type": "stream", "name": "stdout", "text": ["by J. Doe\n"]}]},
    ], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_the_name_is_replaced_by_the_copy_number():
    nb = _nb()
    clean, warnings = anonymized_notebook(nb, A, "Doe, Jane")
    text = json.dumps(clean["cells"][:2])
    assert "Jane" not in text and "Doe" not in text
    assert clean["cells"][1]["source"][0] == f"Name = 'Copy {A}'\n"
    assert clean["cells"][1]["outputs"][0]["data"]["text/markdown"] == f"Copy {A}"
    assert clean["cells"][0]["source"][1] == f"Copy {A}'s answers"
    assert clean["cells"][1]["outputs"][0]["data"]["image/png"] == "SmFuZSBEb2U="  # images left alone
    assert warnings == ["cell 3 still has Doe"]
    assert nb["cells"][1]["source"][0] == "Name = 'Janet Doe'\n"  # the notebook itself is unchanged


def test_the_name_the_student_typed_is_replaced_even_if_the_cover_says_otherwise():
    clean, _ = anonymized_notebook(_nb(), A, "Doe, Jane")  # the cover says Jane, the notebook Janet
    assert "Janet" not in json.dumps(clean)


def test_the_placeholder_name_isnt_taken_for_the_students():
    nb = _nb()
    nb["cells"][1]["source"][0] = "Name = 'Jane Doe'\n"
    clean, _ = anonymized_notebook(nb, A)
    assert clean["cells"][1]["source"][0] == "Name = 'Jane Doe'\n"


def test_combined_pdfs_are_made_from_the_notebook_without_the_name(tmp_path, monkeypatch):
    import kilojoule.export

    (tmp_path / "Submissions").mkdir()
    (tmp_path / "Sorted").mkdir()
    (tmp_path / "Submissions" / "Doe, Jane-P1.ipynb").write_text(json.dumps(_nb()))
    (tmp_path / "Sorted" / f"{A}.pdf").write_bytes(b"%PDF")
    exported = []

    def fake_export(filename, output, engine=None, handwork=None):
        exported.append((filename, json.loads(open(filename, encoding="utf-8").read()), handwork))
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"%PDF")

    monkeypatch.setattr(kilojoule.export, "export_pdf", fake_export)
    monkeypatch.setattr("kilojoule.rubric._exporting.default_jobs", lambda: 1)  # in this process, where it's replaced
    covers = _covers(tmp_path / "covers.csv", [(A, "Doe, Jane"), (B, "Roe, Rick")])
    result = combine_handwork(None, ["P1"], str(tmp_path / "Submissions" / "{name}-{problem}.ipynb"),
                              str(tmp_path / "Sorted" / "{student}.pdf"),
                              str(tmp_path / "Combined" / "{student}-{problem}.pdf"), copies=covers)
    ((filename, nb, handwork),) = exported
    assert "Doe" not in filename and "Jane" not in json.dumps(nb["cells"][:2])
    assert handwork == str(tmp_path / "Sorted" / f"{A}.pdf")
    assert result.files == [tmp_path / "Combined" / f"{A}-P1.pdf"]
    assert not list((tmp_path / "Submissions").glob(".kj-copy-*"))  # the copy is removed
    assert any(f"{A}, P1: the notebook cell 3 still has Doe" in w for w in result.warnings)
    assert any(f"{B}, P1: no notebook matches" in w and "Roe, Rick-P1.ipynb" in w for w in result.warnings)
    assert any(f"{A}, P1: Doe, Jane-P1.ipynb has no copy number typed in" in w for w in result.warnings)


def test_the_copy_number_typed_in_the_notebook():
    from kilojoule.rubric import notebook_copy

    def nb(line):
        return {"cells": [{"cell_type": "code", "source": [line]}]}

    assert notebook_copy(nb(f"Copy = {A}  # mine")) == A
    assert notebook_copy(nb(f"Copy = '{A}'")) == A
    assert notebook_copy(nb("Copy = 0  # your exam's copy number")) is None
    assert notebook_copy(nb("x = 1")) is None


def test_the_typed_copy_number_is_checked_and_finds_a_notebook_the_name_doesnt(tmp_path, monkeypatch):
    import kilojoule.export

    sub = tmp_path / "Submissions"
    sub.mkdir()
    jane = _nb()
    jane["cells"][1]["source"].insert(1, f"Copy = {B}\n")  # Jane typed Rick's number
    (sub / "Doe, Jane-P1.ipynb").write_text(json.dumps(jane))
    rick = _nb()
    rick["cells"][1]["source"] = ["Name = 'R. Roe'\n", f"Copy = {C}\n"]  # filed as "Roe, Richard"
    (sub / "Roe, Richard-P1.ipynb").write_text(json.dumps(rick))
    exported = []

    def fake_export(filename, output, engine=None, handwork=None):
        exported.append(json.loads(open(filename, encoding="utf-8").read()))
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"%PDF")

    monkeypatch.setattr(kilojoule.export, "export_pdf", fake_export)
    monkeypatch.setattr("kilojoule.rubric._exporting.default_jobs", lambda: 1)  # in this process, where it's replaced
    covers = _covers(tmp_path / "covers.csv", [(A, "Doe, Jane"), (C, "Roe, Rick")])
    result = combine_handwork(None, ["P1"], str(sub / "{name}-{problem}.ipynb"), str(tmp_path / "{student}.pdf"),
                              str(tmp_path / "Combined" / "{student}-{problem}.pdf"), copies=covers)
    assert result.files == [tmp_path / "Combined" / f"{A}-P1.pdf", tmp_path / "Combined" / f"{C}-P1.pdf"]
    warnings = " | ".join(result.warnings)
    assert f"Doe, Jane-P1.ipynb says it's copy {B}, but the cover with that name is copy {A}" in warnings
    assert f"{C}, P1: found Roe, Richard-P1.ipynb by the copy number typed in it" in warnings
    assert "R. Roe" not in json.dumps(exported[1])


# ------------------------------------------------------------ grading and linking


def test_grading_by_number_then_linking_the_names(tmp_path):
    rubric = tmp_path / "Exam-Rubric.md"
    rubric.write_text(RUBRIC, encoding="utf-8")
    covers = _covers(tmp_path / "covers.csv", [(B, "Roe, Rick"), (A, "Doe, Jane"), (C, "Poe, Ann")])
    copies = list(read_covers(covers, require_names=False))
    write_score_sheet(rubric, copies, tmp_path / "Scores.xlsx")
    _set(tmp_path / "Scores.xlsx", {("P1", A): 18, ("P1", B): 20})
    fill_rubrics(rubric, tmp_path / "Scores.xlsx", tmp_path / "Graded" / "{student}-Rubric.md",
                 totals=tmp_path / "Totals.csv")
    assert (tmp_path / "Graded" / f"{A}-Rubric.md").exists()
    (tmp_path / "Return").mkdir()
    for n in (A, B):
        writer = pypdf.PdfWriter()
        writer.add_blank_page(612, 792)
        with open(tmp_path / "Return" / f"{n}.pdf", "wb") as f:
            writer.write(f)
    writer = pypdf.PdfWriter()
    for k, n in enumerate((A, B)):
        writer.add_blank_page(300, 300)
        writer.set_page_label(k, k, prefix=n)
    with open(tmp_path / "covers.pdf", "wb") as f:
        writer.write(f)

    result = link_scores(covers, totals=tmp_path / "Totals.csv", output=tmp_path / "Totals-Names.csv",
                         files={str(tmp_path / "Return" / "{student}.pdf"): str(tmp_path / "Named" / "{name}.pdf")},
                         covers_pdf=tmp_path / "covers.pdf")
    rows = list(csv.reader(open(tmp_path / "Totals-Names.csv", encoding="utf-8-sig")))
    assert rows[0][:2] == ["name", "copy"] and rows[1][0] == "possible"
    assert [r[:3] for r in rows[2:]] == [["Doe, Jane", A, "18"], ["Poe, Ann", C, ""], ["Roe, Rick", B, "20"]]
    named = pypdf.PdfReader(str(tmp_path / "Named" / "Doe, Jane.pdf"))
    assert [p.mediabox.width for p in named.pages] == [300, 612]  # the cover first
    assert f"Poe, Ann (copy {C}): no " in " ".join(result.warnings)
    assert len(result.written) == 3


def test_scores_for_a_copy_with_no_name_are_reported(tmp_path):
    (tmp_path / "Totals.csv").write_text(f"student,P1,total\npossible,20,20\n{A},18,18\n{B},17,17\n",
                                         encoding="utf-8")
    covers = _covers(tmp_path / "covers.csv", [(A, "Doe, Jane")])
    result = link_scores(covers, totals=tmp_path / "Totals.csv", output=tmp_path / "out.csv")
    assert f"copy {B} has scores but no name" in " ".join(result.warnings)
    with pytest.raises(ValueError, match="output="):
        link_scores(covers, totals=tmp_path / "Totals.csv")


def test_the_command_line(tmp_path, capsys):
    rubric = tmp_path / "Exam-Rubric.md"
    rubric.write_text(RUBRIC, encoding="utf-8")
    covers = _covers(tmp_path / "covers.csv", [(A, ""), (B, "")])
    assert main(["sheet", str(rubric), "--students", str(covers), "-o", str(tmp_path / "Scores.xlsx")]) == 0
    header = [c.value for c in openpyxl.load_workbook(tmp_path / "Scores.xlsx")["Scores"][1]]
    assert header[-2:] == [A, B]
    (tmp_path / "Totals.csv").write_text(f"student,P1,total\npossible,20,20\n{A},18,18\n", encoding="utf-8")
    _covers(covers, [(A, "Doe, Jane"), (B, "Roe, Rick")])
    assert main(["link", str(covers), "--totals", str(tmp_path / "Totals.csv"), "-o",
                 str(tmp_path / "Named.csv")]) == 0
    assert "Roe, Rick (copy" in capsys.readouterr().out
    assert main(["link", str(covers), "--file", "no-equals-sign"]) == 1
