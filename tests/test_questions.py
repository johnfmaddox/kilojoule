"""Conceptual questions (kilojoule.questions, docs/questions.md): every
type is read, handed out without its answers, and scored"""

import csv

import pytest

from kilojoule import questions as kq
from kilojoule.questions.__main__ import STARTER, main
from kilojoule.questions._read import Check, QuestionSet, read_key
from kilojoule.questions._score import curve_does, plain

STARTER_TEXT = STARTER.read_text(encoding="utf-8")
#: right answers to the starter's questions
RIGHT = {"1": "B", "2": "A, B, D", "3.1": "Laminar", "3.2": "500,000", "3.3": "increases",
         "4.1": "D", "4.2": "e", "4.3": "convection to conduction in the fluid", "4.4": "B",
         "5.1": "A", "5.2": "C", "5.3": "B",
         "6": "More surface area, and each fin stays close to the base temperature.",
         "7": "Free convection limits it.", "8": "0 80; 0.25 50; 0.5 32; 0.75 24; 1 20"}


def one(text):
    return kq.read_questions(text + "\n").questions[0]


def marks(text, **answers):
    question = one(text)
    given = {column: answers.get("a" if len(question.columns) == 1 else f"a{index}", "")
             for index, column in enumerate(question.columns, 1)}
    return list(kq.score_question(question, given).values())


# ------------------------------------------------------------------ reading


def test_starter_has_every_type():
    starter = kq.read_questions(STARTER)
    assert [question.type for question in starter.questions] == list(kq.TYPES)
    assert starter.points == 27
    assert starter.columns == list(RIGHT)


@pytest.mark.parametrize("text, kind, low, high, units", [
    ("5e5 +- 10%", "number", 4.5e5, 5.5e5, ""),
    ("300 K +- 5", "number", 295, 305, "K"),
    ("300 ± 5 K", "number", 295, 305, "K"),
    ("2.0", "number", 1.98, 2.02, ""),
    ("-40 degC", "number", -40.4, -39.6, "degC"),
    ("0.3 .. 0.5 m", "number", 0.3, 0.5, "m"),
])
def test_number_keys(text, kind, low, high, units):
    key = read_key(text)
    assert (key.kind, key.units) == (kind, units)
    assert (key.low, key.high) == pytest.approx((low, high))


@pytest.mark.parametrize("text, accept", [
    ("laminar; streamline", ["laminar", "streamline"]),
    ('"3 m"', ["3 m"]),
    ("2 thermal resistances", ["2 thermal resistances"]),
    (r"$a; b$; c", ["$a; b$", "c"]),
])
def test_text_keys(text, accept):
    assert (read_key(text).kind, read_key(text).accept) == ("text", accept)


def test_math_and_code_are_not_blanks():
    question = one("## Q1. T [blank, 1 point]\n$\\frac{{a}}{{b}}$ and `{{x}}` is {{$\\nu^{{2}}$; nu}}")
    assert len(question.items) == 1
    assert question.items[0].key.accept == ["$\\nu^{{2}}$", "nu"]


def test_labels():
    text = "\n\n".join(f"{head}\n- [x] a\n- [ ] b" for head in (
        "## Question 2: Two [choice]", "## (c) Three [Choice]", "## 10 ways to cool [choice, 2 pts]", "### 7b. Four [choice]"))
    found = kq.read_questions(text).questions
    assert [question.label for question in found] == ["2", "c", "3", "7b"]
    assert [question.title for question in found] == ["Two", "Three", "10 ways to cool", "Four"]
    assert [question.points for question in found] == [1, 1, 2, 1]


def test_a_heading_is_a_question_only_with_a_type():
    text = ("# Flow [optional]\n\n## Given values [kPa]\n\nA line.\n\n## See [short](notes.md)\n\nMore.\n\n"
            "## 1. Drag [N] on a body [choice, 2 points] <!--[id=D-1]-->\n- [x] a\n- [ ] b\n")
    (question,) = kq.read_questions(text).questions
    assert (question.label, question.title, question.type, question.points) == ("D-1", "Drag [N] on a body", "choice", 2)


@pytest.mark.parametrize("text, message", [
    ("## 1. A [choice]\n- [x] a\n- [x] b", "2 choices ticked"),
    ("## 1. A [select]\n- [ ] a\n- [ ] b", "no choice ticked"),
    ("## 1. A [choice]\n- [x] a\n- [ ] a", "twice"),
    ("## 1. A\n- [x] a\n- [ ] b", "no question type"),
    ("## 1. A\nIt is {{b}}", "no question type"),
    ("## 1. A [blank]\nnothing", "no blank"),
    ("## 1. A [blank]\n{{}}", "no blank|empty blank"),
    ("## 1. A [blank]\n{{[x] a; [x] b}}", "one of them ticked"),
    ("## 1. A [table]\n{{a}}", "no table"),
    ("## 1. A [match]\n- a => b", "two or more pairs"),
    ("## 1. A [short]\nwhy?", "no rubric"),
    ("## 1. A [short, 3 points]\nwhy?\n> [!answer]\n> - [2] b", "adds up to 2"),
    ("## 1. A [draw]\nDraw\n> [!answer]\n> - [2] b", "nothing to draw on"),
    ("## 1. A [draw] <!--[x=0..1 y=0..1]-->\n> [!answer]\n> - [2] b {{wiggly}}", "isn't something"),
    ("## 1. A [chioce]\n- [x] a\n- [ ] b", "no question type"),
    ("## 1. A [chioce, 2 points]\nwhy?", r"\[chioce, 2 points\] names no question type"),
    ("## 1. A [2 points] <!--[lines=4]-->\nwhy?", "there is no question type"),
    ("## 1. A [2 points] <!--[choice]-->\n- [x] a\n- [ ] b", r"written in its heading, where it can be seen: \[choice, 2 points\]"),
    ("## 1. A [choice] <!--[lnies=4]-->\n- [x] a\n- [ ] b", "lnies=4 isn't known"),
    ("## 1. A [choice] <!--[bank]-->\n- [x] a\n- [ ] b", "isn't for a choice"),
    ("## 1. A [choice]\n- [x] a\n- [ ] b\n## 1. B [choice]\n- [x] a\n- [ ] b", "there twice"),
    ("Only words\n", "no questions"),
])
def test_mistakes_are_named(text, message):
    with pytest.raises(kq.QuestionError, match=message):
        kq.read_questions(text + "\n")


def test_every_mistake_with_its_line(tmp_path):
    path = tmp_path / "Q.md"
    path.write_text("---\ntitle: T\n---\n\n## 1. A [choice]\n- [x] a\n\n<!--\nlong\n-->\n## 2. B [blank]\nx\n",
                    encoding="utf-8")
    with pytest.raises(kq.QuestionError) as error:
        kq.read_questions(path)
    assert [line.split(":")[0] for line in str(error.value).split("\n")] == ["Q.md, line 5", "Q.md, line 11"]


# ------------------------------------------------------------------ handing out


def test_student_copy_has_no_answers(tmp_path):
    source = tmp_path / "Quiz.md"
    source.write_text(STARTER_TEXT, encoding="utf-8")
    text = kq.write_student(source).read_text(encoding="utf-8")
    for secret in ("[x]", "{{", "=>", "<!--", "[!", "5e5", "streamline", "surface area",
                   "Starts at the wall", "The layer thickens", "One question of each type"):
        assert secret not in text, secret
    # the matches and the bank are in alphabetical order, not the pairs'
    assert text.index("hydraulic diameter") < text.index("outside diameter")
    assert "buoyancy to viscous forces" in text
    axes = (tmp_path / "Quiz-Student-8-axes.svg").read_text(encoding="utf-8")
    assert "temperature (°C)" in axes and "Starts" not in axes
    assert "Quiz-Student-8-axes.svg" in text


def test_key_has_the_answers(tmp_path):
    source = tmp_path / "Quiz.md"
    source.write_text(STARTER_TEXT, encoding="utf-8")
    text = kq.write_key(source).read_text(encoding="utf-8")
    for answer in ("- [x] **B.**", "**laminar; streamline**", "**D. inertia", "**C** (5.2)", "through (0, 80)"):
        assert answer in text


# ------------------------------------------------------------------ scoring


def test_right_answers():
    result = kq.score(STARTER, {"11254": RIGHT})
    assert result.points["11254"] == {"1": 2, "2": 3, "3": 3, "4": 4, "5": 3, "6": 3, "7": 0, "8": 3}
    # only what a person reads is left: the short response and the essay
    assert [row.item for row in result.review] == ["6", "7"]


def test_no_answers():
    result = kq.score(STARTER, {"11254": {}})
    assert result.total("11254") == 0
    assert not result.review


SELECT = "## 1. A [select, 4 points]{}\n- [x] a1\n- [x] b1\n- [ ] c1\n- [ ] d1"


@pytest.mark.parametrize("answer, partial, whole", [
    ("AB", 4, 4), ("b, a", 4, 4), ("A and B", 4, 4), ("A", 2, 0), ("ABC", 2, 0), ("ABCD", 0, 0), ("CD", 0, 0)])
def test_select(answer, partial, whole):
    assert marks(SELECT.format(""), a=answer)[0].points == partial
    assert marks(SELECT.format(" <!--[credit=all]-->"), a=answer)[0].points == whole


@pytest.mark.parametrize("answer, points, why", [
    ("B", 2, ""), ("(b)", 2, ""), ("It falls", 2, ""), ("A", 0, ""), ("AB", 0, "more than one"), ("E", 0, "not one")])
def test_choice(answer, points, why):
    mark = marks("## 1. A [choice, 2 points]\n- [ ] It rises\n- [x] It falls", a=answer)[0]
    assert mark.points == points
    assert mark.why.startswith(why) and bool(mark.why) == bool(why)


@pytest.mark.parametrize("answer, right, why", [
    ("steady-state", True, ""), ("The Steady State.", True, ""), ("steady stat", False, "spelled like steady state"),
    ("transient", False, "not in the key")])
def test_text_blank(answer, right, why):
    mark = marks("## 1. A [blank]\nIt is {{steady state}}", a=answer)[0]
    assert (mark.points == 1, mark.why) == (right, why)


def test_opposites_are_never_right():
    mark = marks("## 1. A [blank]\nIt is {{exothermic}}", a="endothermic")[0]
    assert mark.points == 0


@pytest.mark.parametrize("answer, right, why", [
    ("300 K", True, ""), ("26.85 degC", True, ""), ("300", True, "no units"), ("3 x 10^2 K", True, ""),
    ("T = 301 K", True, ""), ("310 K", False, ""), ("300 kg", False, "units that aren't K"), ("warm", False, "not a number")])
def test_number_blank(answer, right, why):
    mark = marks("## 1. A [blank]\n{{300 K +- 2}}", a=answer)[0]
    assert (mark.points == 1, mark.why) == (right, why)


def test_credit_all_for_a_table():
    text = "## 1. A [table, 4 points] <!--[credit=all]-->\n| a | b |\n| - | - |\n| {{1}} | {{2}} |"
    for answers, total in (({"1.1": "1", "1.2": "2"}, 4), ({"1.1": "1", "1.2": "3"}, 0)):
        assert kq.score(kq.read_questions(text), {"s": answers}).total("s") == total


SHORT = "## 1. A [short]{}\nWhy?\n> [!answer]\n> - [2] area {{{{surface area}}}}\n> - [1] thin {{{{thin; slender}}}}"


def test_short_response():
    mark = marks(SHORT.format(""), a="It has more surface-area.")[0]
    assert (mark.points, mark.why) == (2, "found: area")
    both = "More surface area; it's thin."
    assert marks(SHORT.format(""), a=both)[0].why
    assert not marks(SHORT.format(" <!--[auto]-->"), a=both)[0].why
    assert marks(SHORT.format(" <!--[auto]-->"), a="thinner")[0].why == "none of the phrases found"


@pytest.mark.parametrize("answer, points", [
    ("0 80; 0.25 50; 0.5 32; 0.75 24; 1 20", 3),
    ("(1, 20); (0, 80); (0.5, 32)", 3),  # any order
    ("0 80; 1 20", 2),  # a straight line isn't steepest at the wall
    ("0 20; 0.5 60; 1 80", 0),
    ("0 80; 0.3 40", 1),  # stops early
])
def test_curve(answer, points):
    question = kq.read_questions(STARTER).questions[-1]
    mark = kq.score_question(question, {"8": answer})["8"]
    assert (mark.points, mark.why) == (points, "")


def test_drawing_on_paper_is_looked_at():
    question = kq.read_questions(STARTER).questions[-1]
    assert kq.score_question(question, {"8": "on paper"})["8"].why == "look at the drawing"


def test_each_paper_drawing_has_its_own_points():
    class_ = {"101": {"8": "on paper"}, "102": {"8": "on paper"}}
    listed = kq.score(STARTER, class_).review
    assert [(row.answer, row.students) for row in listed] == [("on paper (101)", 1), ("on paper (102)", 1)]
    result = kq.score(STARTER, class_, {("8", "on paper (101)"): 2})
    assert (result.total("101"), result.total("102")) == (2, 0)
    assert result.waiting == {"101": 0, "102": 1}


@pytest.mark.parametrize("check, does", [
    (Check("rising", (0, 1)), True), (Check("falling", (0, 1)), False), (Check("level", (0, 1)), False),
    (Check("level", (1, 2)), True), (Check("rising", (1, 2)), False), (Check("above", (0.5, 0.4)), True),
    (Check("below", (0.5, 0.4)), False), (Check("through", (1, 1.5), (0.1, 0.6)), True),
    (Check("through", (1, 1.5), (0.1, 0.1)), False)])
def test_curve_checks(check, does):
    assert curve_does(check, [(0, 0), (1, 1), (2, 1)], (0, 2), (0, 2)) is does


def test_plain():
    assert plain("  The Log-Mean   Temperature. ") == "log mean temperature"
    assert plain("a") == "a"


# ------------------------------------------------------------------ files


def test_class_from_a_terminal(tmp_path, capsys):
    quiz, answers = tmp_path / "Quiz.md", tmp_path / "Quiz-Responses.csv"
    names = tmp_path / "copies.txt"
    names.write_text("101\n102\n103\n", encoding="utf-8")
    assert main(["new", str(quiz)]) == 0
    assert main(["new", str(quiz)]) == 1  # never over a file that's there
    for step in ("check", "student", "key"):
        assert main([step, str(quiz)]) == 0
    assert main(["responses", str(quiz), "--students", str(names)]) == 0
    assert main(["responses", str(quiz)]) == 1
    rows = list(csv.DictReader(answers.open(encoding="utf-8-sig")))
    assert [row["student"] for row in rows] == ["101", "102", "103"]
    rows[0].update(RIGHT)
    rows[1].update(RIGHT, **{"3.1": "viscous", "6": "=1+1"})
    rows[2].update({"3.1": "Viscous "})
    with answers.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    capsys.readouterr()
    assert main(["score", str(quiz), str(answers)]) == 0
    assert "4 answers to look at" in capsys.readouterr().out

    review = tmp_path / "Quiz-Responses-Review.csv"
    listed = kq.read_review(review)
    # one line for an answer two students gave
    assert [(row.item, row.answer, row.students) for row in listed if row.item == "3.1"] == [("3.1", "viscous", 2)]
    assert "'=1+1" in review.read_text(encoding="utf-8-sig")

    lines = list(csv.DictReader(review.open(encoding="utf-8-sig")))
    for line in lines:
        line["points"] = {"3.1": "0.5", "6": "1", "7": "4"}[line["item"]]
    with review.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, lines[0])
        writer.writeheader()
        writer.writerows(lines)
    for _ in range(2):  # the points typed in are kept
        result, scores, _ = kq.score_file(quiz, answers)
        assert set(result.waiting.values()) == {0}
        assert result.points["102"]["3"] == 2.5 and result.points["103"]["3"] == 0.5
        assert result.points["101"]["7"] == 4
    table = list(csv.DictReader(scores.open(encoding="utf-8-sig")))
    assert [row["to review"] for row in table] == ["0", "0", "0"]
    assert table[2]["total"] == "0.5"


def _parts(points, count):
    """A question with `count` blanks, each worth the same"""
    cells = " | ".join(f"{{{{{index}}}}}" for index in range(1, count + 1))
    return (f"## 1. A [table, {points} point]\n| {' | '.join('abcdefgh'[:count])} |\n"
            f"|{' - |'*count}\n| {cells} |\n")


@pytest.mark.parametrize("right, points", [(1, 0.13), (3, 0.38), (5, 0.63), (7, 0.88), (8, 1)])
def test_a_half_hundredth_is_rounded_up(right, points):
    question = one(_parts(1, 8))
    answers = {column: str(index if index <= right else 99) for index, column in enumerate(question.columns, 1)}
    result = kq.score(QuestionSet("Quiz", [question]), {"a": answers})
    assert result.points["a"] == {"1": points} and result.total("a") == points


@pytest.mark.parametrize("count, each", [(8, 0.13), (6, 0.17)])
def test_parts_rounded_up_dont_add_to_more_than_the_question(count, each):
    question = one(_parts(1, count))
    answers = {column: "99" for column in question.columns}
    decisions = {(column, "99"): each for column in question.columns}
    result = kq.score(QuestionSet("Quiz", [question]), {"a": answers}, decisions)
    assert result.points["a"] == {"1": 1}


def test_response_files_that_dont_fit(tmp_path):
    starter = kq.read_questions(STARTER)
    path = tmp_path / "R.csv"
    path.write_text("student,1,99\na,B,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Not known: 99.*Missing: 2"):
        kq.read_responses(starter, path)
    kq.write_responses(starter, path, ["a", "a"])
    with pytest.raises(ValueError, match="a twice"):
        kq.read_responses(starter, path)


def test_points_that_dont_fit(tmp_path):
    path = tmp_path / "R-Review.csv"
    path.write_text("question,item,answer,students,suggested,out of,points,why\n1,1,x,1,0,2,3,look\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row 2: points '3'"):
        kq.read_review(path)


def test_the_report_counts_one_of_a_thing_in_the_singular():
    quiz = "# Quiz\n\n## 1. A [1 point] <!--[short]-->\nWhy?\n> [!answer]\n> - [1] area {{surface area}}\n"
    one_student = kq.score(quiz, {"101": {"1": "more surface area"}}).report().splitlines()
    assert (one_student[0], one_student[-1]) == ("Quiz: 1 student, 1 point", "1 answer to look at")
    two = kq.score(quiz, {"101": {"1": "more surface area"}, "102": {"1": "it's thin"}}).report().splitlines()
    assert (two[0], two[-1]) == ("Quiz: 2 students, 1 point", "2 answers to look at")
