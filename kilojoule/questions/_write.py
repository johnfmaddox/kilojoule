"""The student copy and the answer key of a question file, as Markdown"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Union
from urllib.parse import quote

from .._uncertainty import _digits
from ..rubric._frontmatter import yaml_string
from ._read import BLANK, LETTERS, LIST, Question, QuestionSet, read_questions

RULE = "\\_" * 12  # a line to write on, escaped so Markdown doesn't read it


def write_student(questions: Union[QuestionSet, str, Path], path: Optional[Union[str, Path]] = None) -> Path:
    """Write what students get, ``<name>-Student.md``: no answers, rubrics or feedback::

        from kilojoule import questions
        made = questions.write_student("Convection concepts.md")
        made.name    # 'Convection concepts-Student.md', written beside the question file

    :param questions: a question file's path, or the questions read from it
    :param path: the file to write (default: beside the question file)
    """
    return _write(questions, path, key=False)


def write_key(questions: Union[QuestionSet, str, Path], path: Optional[Union[str, Path]] = None) -> Path:
    """Write the answer key, ``<name>-Key.md``::

        from kilojoule import questions
        made = questions.write_key("Convection concepts.md")
        made.name    # 'Convection concepts-Key.md', written beside the question file

    :param questions: a question file's path, or the questions read from it
    :param path: the file to write (default: beside the question file)
    """
    return _write(questions, path, key=True)


def _write(questions, path, key) -> Path:
    if not isinstance(questions, QuestionSet):
        questions = read_questions(questions)
    kind = "Key" if key else "Student"
    if path is None:
        if questions.path is None:
            raise ValueError("give the file to write: these questions weren't read from one")
        path = questions.path.with_name(f"{questions.path.stem}-{kind}.md")
    path = Path(path)
    title = questions.title + (" (key)" if key else "")
    out = [f"---\ntitle: {yaml_string(title)}\n---"]
    for part in questions.parts:
        if isinstance(part, str):
            out.append(part)
            continue
        axes = None
        if part.type == "draw" and part.axis("x"):
            axes = path.with_name(f"{path.stem}-{part.label}-axes.svg")
            axes.write_text(axes_svg(part), encoding="utf-8", newline="\n")
        out.append(_question(part, key, axes))
    path.write_text("\n\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return path


def _question(question: Question, key: bool, axes: Optional[Path]) -> str:
    points = f"{question.points:g} point{'' if question.points == 1 else 's'}"
    out = [f"{'#' * question.level} {question.label}. {question.title}".rstrip() + f" [{points}]"]
    text = question.text
    for index, item in enumerate(question.items):
        text = text.replace(BLANK.format(index), _blank(question, item, key))
    if question.type in ("choice", "select"):
        rows = [f"- [{'x' if key and ok else ' '}] **{letter}.** {choice}"
                for letter, (choice, ok) in zip(LETTERS, question.choices)]
        if question.type == "select":
            rows = ["*Select all that apply.*", "", *rows]
        text = text.replace(LIST, "\n" + "\n".join(rows))
    elif question.type == "match":
        rows = [f"- {f'**{_letter(item.key)}**' if key else RULE} ({item.id}) {item.prompt}" for item in question.items]
        text = text.replace(LIST, "\n" + "\n".join(rows + ["", "*Write the letter of its match:*", ""]
                                                   + _options(question.bank)))
    out.append(re.sub(r"\n{3,}", "\n\n", text).strip("\n"))
    if question.options.get("bank"):
        out.append("*Write the letter or the words. A choice can be used more than once, or not at all:*\n\n"
                   + "\n".join(_options(question.bank)))
    if axes:
        out.append(f"![Axes to draw on]({quote(axes.name)})")
    if key:
        out += _answers(question)
    elif question.type in ("short", "essay"):
        words = question.options.get("words")
        out.append(f"*Your answer{f' (about {words} words)' if words else ''}:*")
        out.append("\n\n".join([RULE * 5] * int(question.options.get("lines", 0))))
    return "\n\n".join(part for part in out if part)


def _blank(question: Question, item, key: bool) -> str:
    if key:
        letter = f"{_letter(item.key)}. " if question.bank else ""
        return f"**{letter}{item.key.shown}**"
    number = f" ({item.id})" if len(question.items) > 1 else ""
    if item.key.kind == "pick" and not question.bank:
        return f"[ {' / '.join(item.key.options)} ]{number}"
    return RULE + number


def _letter(key) -> str:
    return LETTERS[key.options.index(key.accept[0])]


def _options(options) -> List[str]:
    return [f"- **{letter}.** {option}" for letter, option in zip(LETTERS, options)]


def _answers(question: Question) -> List[str]:
    rows = question.answer.split("\n") if question.answer else []
    if question.rubric:
        rows += [""] * bool(rows)
        for credit in question.rubric:
            looks = credit.phrases or [_check(check) for check in credit.checks]
            rows.append(f"- **[{credit.points:g}]** {credit.text}"
                        + (f" (looks for: {'; '.join(looks)})" if looks else ""))
    out = ["\n".join(["> [!success] Answer", *(f"> {row}".rstrip() for row in rows)])] if rows else []
    if question.feedback:
        out.append("\n".join(["> [!note] Feedback", *(f"> {row}".rstrip() for row in question.feedback.split("\n"))]))
    return out


def _check(check) -> str:
    if check.kind in ("rising", "falling", "level"):
        return f"{check.kind} {check.at[0]:g}..{check.at[1]:g}"
    near = f" ± ({check.tol[0]:g}, {check.tol[1]:g})" if check.tol else ""
    return f"{check.kind} ({check.at[0]:g}, {check.at[1]:g}){near}"


def axes_svg(question: Question, divisions: int = 10) -> str:
    """Axes with a grid, to draw a curve on"""
    from html import escape

    left, top, width, height = 70, 15, 400, 300
    (x0, x1), (y0, y1) = question.axis("x"), question.axis("y")
    rows = []
    for index in range(divisions + 1):
        share = index / divisions
        x, y = left + share * width, top + height - share * height
        color = "#777" if index in (0, divisions) else "#ccc"
        rows.append(f'<path d="M{x:g} {top}V{top + height}M{left} {y:g}H{left + width}" stroke="{color}"/>')
        if index % 2 == 0:
            across, up = (_digits.as_text(a + share * (b - a), 4) for a, b in ((x0, x1), (y0, y1)))
            rows.append(f'<text x="{x:g}" y="{top + height + 18}" text-anchor="middle">{across}</text>')
            rows.append(f'<text x="{left - 8}" y="{y + 4:g}" text-anchor="end">{up}</text>')
    labels = [escape(str(question.options.get(name, ""))) for name in ("xlabel", "ylabel")]
    middle = top + height / 2
    rows.append(f'<text x="{left + width / 2:g}" y="{top + height + 40}" text-anchor="middle">{labels[0]}</text>')
    rows.append(f'<text x="18" y="{middle:g}" text-anchor="middle" '
                f'transform="rotate(-90 18 {middle:g})">{labels[1]}</text>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 490 365" width="490" height="365" '
            'font-family="sans-serif" font-size="13" fill="black">\n<rect width="490" height="365" fill="white"/>\n'
            + "\n".join(rows) + "\n</svg>\n")
