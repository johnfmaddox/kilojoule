# -*- coding: utf-8 -*-
"""Tests for grading a class with kilojoule.rubric: plain-text rubric text and
the rubric's score-sheet rows. The sheets themselves are tested in
test_score_sheet.py."""

import pytest

from kilojoule.rubric import score_rows
from kilojoule.rubric._plaintext import latex_to_text, text_with_math
from kilojoule.rubric._scores import keyed_text


# ---------------------------------------------------------------- plain text
@pytest.mark.parametrize(
    "latex, text",
    [
        (r"{T}_{ 1 } = 308.13\ \mathrm{K}", "T₁ = 308.13 K"),
        (r"{T}_{ {2s} }", "T₂ₛ"),
        (r"\dot{m}_{\mathrm{fuel}}", "ṁ_fuel"),
        (r"{\omega}_{ {10} }", "ω₁₀"),
        (r"0.003\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kg}_{\mathrm{a}}}", "0.003 kg_w/kg_a"),
        (r"\mathrm{O_2}+3.76\,\mathrm{N_2}\rightarrow 12\,\mathrm{CO_2}", "O₂+3.76 N₂ → 12 CO₂"),
        (r"\sqrt{ 2 \cdot c_{p} \cdot \left( {T}_{ 4 } - {T}_{ 5 } \right) }", "√(2·c_p·(T₄-T₅))"),
        (r"{V}^{2}", "V²"),
        (r"25^\circ\mathrm{C}", "25°C"),
        (r"\cancelto{0}{\dot{Q}}", "Q̇"),
    ],
)
def test_latex_to_text(latex, text):
    assert latex_to_text(latex) == text


def test_text_with_math_converts_inline_math():
    assert text_with_math("Draw states $7$-$11$ on the chart") == "Draw states 7-11 on the chart"


# ---------------------------------------------------------------- rubric rows
RUBRIC = """\
---
title: 'Brayton cycle'
author: student_name
generated-by: kilojoule.export_rubric
---

- [ / 1] outside any part, not counted

#### *Compressor*

##### (a) ( / 6 ) Compressor exit state

- [ / 4] State 2:
  Exit pressure: ${p}_{ 2 } = 800\\ \\mathrm{kPa}$
  Exit temperature: ${T}_{ 2 } = 600\\ \\mathrm{K}$
- [ / 2] Work: $w_{c} = 300\\ \\mathrm{kJ/kg}$
- A note without points

##### (b) ( / 10 ) Sketch the T-s diagram

#### *Turbine*

##### (c) ( / 4 ) Turbine work

- [ / 4] $w_{t} = 500\\ \\mathrm{kJ/kg}$
"""


def test_score_rows_follow_rubric_structure():
    rows = score_rows(RUBRIC)
    assert [(r.id, r.points, r.kind, r.children) for r in rows] == [
        ("P1", 20, "score", ["P1.a", "P1.b", "P1.c"]),
        ("P1 codes", None, "codes", []),
        ("P1.a", 6, "score", ["P1.a.1", "P1.a.2"]),
        ("P1.a.1", 4, "score", []),
        ("P1.a.2", 2, "score", []),
        ("P1.b", 10, "score", []),  # a part without items
        ("P1.c", 4, "score", ["P1.c.1"]),
        ("P1.c.1", 4, "score", []),
    ]
    text = {r.id: (r.label, r.details) for r in rows}
    # an item's text in full: its first line, then the rest below it
    assert text["P1.a.1"] == ("State 2:", ["Exit pressure: p₂ = 800 kPa", "Exit temperature: T₂ = 600 K"])
    assert text["P1.a.2"] == ("Work: w_c = 300 kJ/kg", [])
    assert text["P1.b"] == ("(b) Sketch the T-s diagram", [])
    assert text["P1"] == ("Brayton cycle", [])


def test_score_rows_numbers_problems_of_combined_rubric():
    text = "---\ntitle: Exam\n---\n\n## Problem 1: A\n\n##### (a) ( / 5 ) x\n\n- [ / 5] y\n\n" \
           "## Problem 2: B\n\n( / 10 )\n"
    rows = score_rows(text)
    assert [r.id for r in rows] == ["P1", "P1 codes", "P1.a", "P1.a.1", "P2", "P2 codes"]
    keyed = keyed_text(text, rows)  # a problem's id goes on its heading, not its score line
    assert "## Problem 2: B `P2`\n\n( / 10 )\n" in keyed


def test_score_rows_reject_duplicate_part_labels():
    with pytest.raises(ValueError, match=r"two parts labeled \(a\)"):
        score_rows("##### (a) ( / 1 ) x\n\n- [ / 1] y\n\n##### (a) ( / 1 ) z\n")


def test_keyed_text_shows_row_ids():
    keyed = keyed_text(RUBRIC, score_rows(RUBRIC))
    assert "- [ / 4] `P1.a.1` State 2:" in keyed
    assert "##### (b) ( / 10 ) `P1.b` Sketch" in keyed
