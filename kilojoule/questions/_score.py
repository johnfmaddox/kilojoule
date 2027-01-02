"""Scoring responses to a question file

Every way of asking gives the same thing back: a CSV with a row per
student and a column per answer. :func:`score` settles what it can and
lists the rest, each different answer once, for a person to mark.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .._uncertainty import _digits
from ._read import LETTERS, NUMBER, Check, Key, Question, QuestionSet, number, read_questions

#: a wrong answer spelled this much like a right one is pointed out
CLOSE = 0.8
#: how near a drawn curve must come, as a fraction of each axis
NEAR = 0.05
STUDENT = "student"
#: why a drawing that isn't points is listed: one line for each student
ON_PAPER = "look at the drawing"
REVIEW_COLUMNS = ("question", "item", "answer", "students", "suggested", "out of", "points", "why")


@dataclass
class Mark:
    """An answer's points. With ``why``, they're a suggestion to be looked at"""

    points: float
    out_of: float
    why: str = ""


@dataclass
class ToReview:
    """An answer to look at, once for all the students who gave it"""

    question: str
    item: str
    answer: str
    students: int
    suggested: float
    out_of: float
    points: Optional[float]
    why: str


@dataclass
class Scores:
    questions: QuestionSet
    #: student: {question: points}
    points: Dict[str, Dict[str, float]]
    #: student: how many of their answers nobody has looked at yet
    waiting: Dict[str, int]
    review: List[ToReview]
    #: column: how many students got full points, of how many
    right: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    def total(self, student: str) -> float:
        return _hundredths(sum(self.points[student].values()))

    def report(self) -> str:
        left = [row for row in self.review if row.points is None]
        lines = [f"{self.questions.title}: {_count(len(self.points), 'student')}, {_count(self.questions.points, 'point')}"]
        if self.points:
            totals = [self.total(student) for student in self.points]
            average = _digits.as_text(sum(totals) / len(totals), 3)
            lines.append(f"  average {average}, from {min(totals):g} to {max(totals):g}")
        for column, (right, count) in self.right.items():
            lines.append(f"  {column}: {right} of {count} right")
        lines.append(f"{_count(len(left), 'answer')} to look at" if left else "Nothing left to look at")
        return "\n".join(lines)


def _count(number: float, what: str) -> str:
    """``1 student``, ``3 students``, ``2.5 points``"""
    return f"{number:g} {what}" if number == 1 else f"{number:g} {what}s"


# ------------------------------------------------------------------ answers


def plain(text: str) -> str:
    """Text as compared: no case, accents of form, hyphens, articles or end marks"""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[-‐-―_\s]+", " ", text).strip(" .,;:!?'\"")
    return re.sub(r"^(?:the|an?)\s+(?=\S)", "", text)


def _picked(answer: str, options: Sequence[str]) -> Optional[int]:
    """The option an answer names, by its letter or its words"""
    words = [plain(option) for option in options]
    if plain(answer) in words:
        return words.index(plain(answer))
    letter = answer.strip().strip("().").upper()
    if len(letter) == 1 and letter in LETTERS[:len(options)]:
        return LETTERS.index(letter)
    return None


def _score_key(key: Key, answer: str) -> Tuple[bool, str]:
    """Whether it's right, and what to look at if that isn't certain"""
    if key.kind == "pick":
        found = _picked(answer, key.options)
        if found is None:
            return False, "not one of the choices"
        return key.options[found] == key.accept[0], ""
    if key.kind == "number":
        return _score_number(key, answer)
    said = plain(answer)
    keys = [plain(accept) for accept in key.accept]
    if said in keys:
        return True, ""
    near = max(key.accept, key=lambda accept: SequenceMatcher(None, plain(accept), said).ratio())
    if SequenceMatcher(None, plain(near), said).ratio() >= CLOSE:
        return False, f"spelled like {near}"
    return False, "not in the key"


def _score_number(key: Key, answer: str) -> Tuple[bool, str]:
    text = answer.strip().replace("−", "-")
    text = re.sub(r"\s*[x×*]\s*10\s*(?:\^|\*\*)?\s*\{?([-+]?\d+)\}?", r"e\1", text)
    match = re.match(rf"[^\d.+-]*({NUMBER})(?:\s*(.*))?$", text)
    if not match:
        return False, "not a number"
    value, units = number(match[1]), (match[2] or "").strip()
    slack = 1e-9 * max(abs(key.low), abs(key.high))

    def inside(value):
        return key.low - slack <= value <= key.high + slack

    if key.units and units:
        from ..units import Quantity
        try:
            return inside(Quantity(value, units).to(key.units).magnitude), ""
        except Exception:
            return False, f"units that aren't {key.units}"
    if inside(value):
        return True, "no units" if key.units else ""
    return False, "given with units" if units else ""


def _points_of(answer: str) -> Optional[List[Tuple[float, float]]]:
    """A curve's points, ``0 80; 0.5 60``"""
    points = []
    for part in filter(str.strip, answer.split(";")):
        match = re.fullmatch(rf"\s*\(?\s*({NUMBER})[\s,]+({NUMBER})\s*\)?\s*", part)
        if not match:
            return None
        points.append((float(match[1]), float(match[2])))
    return sorted(points) if len(points) > 1 else None


def curve_does(check: Check, points: Sequence[Sequence[float]], x_axis: Sequence[float],
               y_axis: Sequence[float]) -> bool:
    """Whether the curve through the points does what the check asks"""
    import numpy as np

    xs, ys = (np.array(values) for values in zip(*points))
    span_x, span_y = x_axis[1] - x_axis[0], y_axis[1] - y_axis[0]
    if check.kind in ("rising", "falling", "level"):
        low, high = check.at
        if xs[0] > low + NEAR * span_x or xs[-1] < high - NEAR * span_x:
            return False  # not drawn over the range
        drawn = np.interp(np.linspace(max(low, xs[0]), min(high, xs[-1]), 41), xs, ys)
        if check.kind == "level":
            return bool(np.ptp(drawn) <= NEAR * span_y)
        if check.kind == "falling":
            drawn = -drawn
        # a hand's wobble is forgiven, a flat line isn't
        wobble = np.max(np.maximum.accumulate(drawn) - drawn)
        return bool(wobble <= NEAR * span_y / 2 and drawn[-1] - drawn[0] > NEAR * span_y)
    x, y = check.at
    near_x, near_y = check.tol or (NEAR * span_x, NEAR * span_y)
    if check.kind == "through":
        across = np.linspace(max(x - near_x, xs[0]), min(x + near_x, xs[-1]), 81)
        if x + near_x < xs[0] or x - near_x > xs[-1]:
            return False
        drawn = np.interp(across, xs, ys)
        return bool(drawn.min() <= y + near_y and drawn.max() >= y - near_y)
    if not xs[0] - near_x <= x <= xs[-1] + near_x:
        return False
    drawn = np.interp(x, xs, ys)
    return bool(drawn > y if check.kind == "above" else drawn < y)


# ------------------------------------------------------------------ a question


def score_question(question: Question, answers: Mapping[str, str]) -> Dict[str, Mark]:
    """The marks of one student's answers: ``{column: Mark}``"""
    marks = {}
    each = question.points / len(question.columns)
    for index, column in enumerate(question.columns):
        answer = (answers.get(column) or "").strip()
        if not answer:
            marks[column] = Mark(0.0, each)
        elif question.items:
            right, why = _score_key(question.items[index].key, answer)
            marks[column] = Mark(each if right else 0.0, each, why)
        elif question.choices:
            marks[column] = _score_choices(question, answer)
        elif question.type == "draw":
            marks[column] = _score_curve(question, answer)
        else:
            marks[column] = _score_text(question, answer)
    return marks


def _score_choices(question: Question, answer: str) -> Mark:
    options = [text for text, _ in question.choices]
    out_of = question.points
    whole = _picked(answer, options)
    if whole is not None:
        picked = {whole}
    else:
        letters = re.sub(r"[\s,;/&+().]|\band\b", "", answer).upper()
        if not letters or any(letter not in LETTERS[:len(options)] for letter in letters):
            return Mark(0.0, out_of, "not one of the choices")
        picked = {LETTERS.index(letter) for letter in letters}
    right = {index for index, (_, ok) in enumerate(question.choices) if ok}
    if question.type == "choice":
        if len(picked) > 1:
            return Mark(0.0, out_of, "more than one choice")
        return Mark(out_of if picked == right else 0.0, out_of)
    if question.options.get("credit") == "all":
        return Mark(out_of if picked == right else 0.0, out_of)
    share = (len(picked & right) - len(picked - right)) / len(right)
    return Mark(out_of * max(0.0, share), out_of)


def _score_text(question: Question, answer: str) -> Mark:
    """Finds the rubric's phrases. Only a suggestion, unless the question says auto"""
    said = f" {re.sub(r'[^\w ]', ' ', plain(answer))} "
    said = re.sub(r"\s+", " ", said)
    points, found, looked = 0.0, [], False
    for credit in question.rubric:
        looked = looked or bool(credit.phrases)
        phrases = (re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", plain(phrase))).strip() for phrase in credit.phrases)
        if any(f" {phrase} " in said for phrase in phrases):
            points += credit.points
            found.append(credit.text)
    if question.options.get("auto") and len(found) == len(question.rubric):
        return Mark(points, question.points)
    why = "found: " + "; ".join(found) if found else "none of the phrases found" if looked else "read it"
    return Mark(points, question.points, why)


def _score_curve(question: Question, answer: str) -> Mark:
    x_axis, y_axis = question.axis("x"), question.axis("y")
    points = _points_of(answer) if x_axis else None
    if points is None:
        return Mark(0.0, question.points, ON_PAPER)
    total, missed, unchecked = 0.0, [], []
    for credit in question.rubric:
        if not credit.checks:
            unchecked.append(credit.text)
        elif all(curve_does(check, points, x_axis, y_axis) for check in credit.checks):
            total += credit.points
        else:
            missed.append(credit.text)
    why = "look for: " + "; ".join(unchecked) if unchecked else ""
    if why and missed:
        why += " (not found: " + "; ".join(missed) + ")"
    return Mark(total, question.points, why)


# ------------------------------------------------------------------ a class


def score(questions: Union[QuestionSet, str, Path], responses: Mapping[str, Mapping[str, str]],
          decisions: Optional[Mapping[Tuple[str, str], float]] = None) -> Scores:
    """Score a class's responses::

        from kilojoule import questions
        answers = {"Doe, Jane": {"1": "B", "2": "A B D"},     # each student's answer to questions 1 and 2
                   "Roe, Rick": {"1": "A", "2": "A B"}}
        result = questions.score("Convection concepts.md", answers)
        result.points["Roe, Rick"]["2"]    # 2.0 of 3 points: one of the three right choices is missing
        result.total("Doe, Jane")          # 5.0
        print(result.report())             # how many got each answer right, and how many answers to look at

    :param questions: a question file's path, or the questions read from it
    :param responses: ``{student: {column: answer}}``
    :param decisions: ``{(column, answer): points}``, the points a person
        gave the answers on the review list. They replace the points given
        here, for every student with that answer.
    """
    if not isinstance(questions, QuestionSet):
        questions = read_questions(questions)
    decided = {(column, _same(answer)): points for (column, answer), points in (decisions or {}).items()}
    points: Dict[str, Dict[str, float]] = {}
    waiting: Dict[str, int] = {}
    review: Dict[Tuple[str, str], ToReview] = {}
    right: Counter = Counter()
    for student, answers in responses.items():
        points[student], waiting[student] = {}, 0
        for question in questions.questions:
            marks = score_question(question, answers)
            for column, mark in marks.items():
                answer = (answers.get(column) or "").strip()
                if mark.why == ON_PAPER:  # "on paper" is no answer to share: each drawing is its own
                    answer = f"{answer} ({student})"
                decision = decided.get((column, _same(answer))) if answer else None
                if mark.why:
                    row = review.setdefault((column, _same(answer)), ToReview(
                        question.label, column, answer, 0, _hundredths(mark.points), _hundredths(mark.out_of),
                        decision, mark.why))
                    row.students += 1
                    waiting[student] += decision is None
                if decision is not None:
                    mark.points = decision
                right[column] += mark.points >= mark.out_of - 0.005
            if question.options.get("credit") == "all" and question.items:
                whole = all(mark.points >= mark.out_of - 0.005 for mark in marks.values())
                points[student][question.label] = question.points if whole else 0.0
            else:
                # its parts' points, each rounded up in the review list, can add up to more than it's worth
                earned = min(sum(mark.points for mark in marks.values()), question.points)
                points[student][question.label] = _hundredths(earned)
    order = {column: index for index, column in enumerate(questions.columns)}
    rows = sorted(review.values(), key=lambda row: (order[row.item], not row.why.startswith("spelled"), -row.students))
    return Scores(questions, points, waiting, rows,
                  {column: (right[column], len(points)) for column in questions.columns})


def _hundredths(points: float) -> float:
    """Points to two decimals, a half rounded up: an eighth of a point is
    0.13"""
    return _digits.half_up(float(points), place=-2)


def _same(answer: str) -> str:
    return re.sub(r"\s+", " ", answer).strip().casefold()


# ------------------------------------------------------------------ files


def _safe(text: str) -> str:
    """An answer as a spreadsheet's text, never one of its formulas"""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "'") else text


def _unsafe(text: str) -> str:
    return text[1:] if text[:1] == "'" and text[1:2] in ("=", "+", "-", "@", "'") else text


def _rows(path: Union[str, Path]) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = [{(name or "").strip(): value or "" for name, value in row.items() if isinstance(value, (str, type(None)))}
                for row in reader]
        return [name.strip() for name in reader.fieldnames or []], rows


def _write(path: Union[str, Path], header: Sequence[str], rows) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def read_responses(questions: QuestionSet, path: Union[str, Path]) -> Dict[str, Dict[str, str]]:
    """``{student: {column: answer}}`` from a CSV with a row per student"""
    header, rows = _rows(path)
    wrong = [name for name in header if name and name not in (STUDENT, *questions.columns)]
    missing = [name for name in (STUDENT, *questions.columns) if name not in header]
    if wrong or missing:
        raise ValueError(f"{Path(path).name}'s columns don't fit the questions."
                         + (f" Not known: {', '.join(wrong)}." if wrong else "")
                         + (f" Missing: {', '.join(missing)}." if missing else ""))
    responses: Dict[str, Dict[str, str]] = {}
    for row in rows:
        student = row.pop(STUDENT).strip()
        if not student:
            if any(value.strip() for value in row.values()):
                raise ValueError(f"{Path(path).name} has a row of answers with no student")
            continue
        if student in responses:
            raise ValueError(f"{Path(path).name} has {student} twice")
        responses[student] = {name: _unsafe(value) for name, value in row.items()}
    return responses


def write_responses(questions: QuestionSet, path: Union[str, Path], students: Sequence[str] = ()) -> None:
    """An empty response file, to type answers into"""
    _write(path, [STUDENT, *questions.columns], ([student] for student in students))


def read_review(path: Union[str, Path]) -> List[ToReview]:
    """The review list, with the points typed into it"""
    header, rows = _rows(path)
    if any(name not in header for name in REVIEW_COLUMNS):
        raise ValueError(f"{Path(path).name} isn't a review list: its columns are {', '.join(REVIEW_COLUMNS)}")
    review = []
    for line, row in enumerate(rows, 2):
        typed = row["points"].strip()
        try:
            points = float(typed) if typed else None
            out_of = float(row["out of"])
            fits = points is None or 0 <= points <= out_of + 0.005
            review.append(ToReview(row["question"], row["item"], _unsafe(row["answer"]), int(row["students"]),
                                   float(row["suggested"]), out_of, points, row["why"]))
        except ValueError:
            fits = False
        if not fits:
            raise ValueError(f"{Path(path).name}, row {line}: points {typed!r} should be a number "
                             f"from 0 to {row['out of']}")
    return review


def score_file(questions: Union[QuestionSet, str, Path], responses: Union[str, Path]) -> Tuple[Scores, Path, Path]:
    """Score a response file, and write the scores and the review list beside it

    ``Quiz.csv`` gives ``Quiz-Scores.csv`` and ``Quiz-Review.csv``. Type
    points into the review list and run it again: they're used, and kept.

    For a class's answers typed into ``Quiz 2.csv``::

        from kilojoule import questions
        result, scores, review = questions.score_file("Convection concepts.md", "Quiz 2.csv")
        print(result.report())     # how many got each answer right, and how many answers to look at
        scores.name, review.name   # ('Quiz 2-Scores.csv', 'Quiz 2-Review.csv')

    :param questions: a question file's path, or the questions read from it
    :param responses: the CSV, with a row per student and a column per answer
    """
    if not isinstance(questions, QuestionSet):
        questions = read_questions(questions)
    responses = Path(responses)
    scores_path = responses.with_name(f"{responses.stem}-Scores.csv")
    review_path = responses.with_name(f"{responses.stem}-Review.csv")
    earlier = read_review(review_path) if review_path.exists() else []
    typed = [row for row in earlier if row.points is not None]
    result = score(questions, read_responses(questions, responses),
                   {(row.item, row.answer): row.points for row in typed})
    listed = {(row.item, _same(row.answer)) for row in result.review}
    kept = [row for row in typed if (row.item, _same(row.answer)) not in listed]
    _write(review_path, REVIEW_COLUMNS, (
        [row.question, row.item, _safe(row.answer), row.students, f"{row.suggested:g}", f"{row.out_of:g}",
         "" if row.points is None else f"{row.points:g}", _safe(row.why)] for row in result.review + kept))
    labels = [question.label for question in questions.questions]
    _write(scores_path, [STUDENT, *labels, "total", "out of", "to review"], (
        [student, *(f"{marks[label]:g}" for label in labels), f"{result.total(student):g}",
         f"{questions.points:g}", result.waiting[student]] for student, marks in result.points.items()))
    return result, scores_path, review_path
