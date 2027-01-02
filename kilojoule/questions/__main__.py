"""``kilojoule questions``: check, hand out and score conceptual questions"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import TYPES, read_questions, score_file, write_key, write_responses, write_student

STARTER = Path(__file__).with_name("starter.md")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="kilojoule questions", description=__doc__.split(": ", 1)[1])
    steps = parser.add_subparsers(dest="step", required=True)

    def step(name, does):
        made = steps.add_parser(name, help=does, description=does)
        made.add_argument("file", type=Path, help="the question file (Markdown)")
        return made

    step("new", "Write a starter question file, with one question of each type")
    step("check", "List the questions, and what's wrong with them")
    for name, does in (("student", "Write the copy students get, without answers"),
                       ("key", "Write the answer key")):
        step(name, does).add_argument("-o", "--output", type=Path, help="the file to write")
    empty = step("responses", "Write an empty response file, to type answers into")
    empty.add_argument("-o", "--output", type=Path, help="the file to write")
    empty.add_argument("--students", type=Path, help="a text file of students or copy numbers, one per line")
    step("score", "Score a response file, and list the answers a person should look at").add_argument(
        "responses", type=Path, help="the response file (CSV)")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.step == "new":
        with open(args.file, "x", encoding="utf-8", newline="\n") as file:
            file.write(STARTER.read_text(encoding="utf-8"))
        print(f"Wrote {args.file}")
        return 0
    questions = read_questions(args.file)
    for warning in questions.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    if args.step == "check":
        print(f"{questions.title}: {len(questions.questions)} questions, {questions.points:g} points")
        for question in questions.questions:
            print(f"  {question.label}. {question.title or '(no title)'}: {TYPES[question.type]}, "
                  f"{question.points:g} point{'' if question.points == 1 else 's'}; {_scored(question)}")
    elif args.step == "responses":
        output = args.output or args.file.with_name(f"{args.file.stem}-Responses.csv")
        if output.exists():
            raise ValueError(f"{output} is there already, and may have answers in it. Give another name with --output")
        names = args.students.read_text(encoding="utf-8-sig").splitlines() if args.students else []
        write_responses(questions, output, [name.strip() for name in names if name.strip()])
        print(f"Wrote {output}")
    elif args.step == "score":
        result, scores, review = score_file(questions, args.responses)
        print(result.report())
        print(f"Wrote {scores}\nWrote {review}")
    else:
        print(f"Wrote {(write_student if args.step == 'student' else write_key)(questions, args.output)}")
    return 0


def _scored(question) -> str:
    """How it's scored, for ``check``"""
    if question.type == "draw":
        checked = sum(bool(credit.checks) for credit in question.rubric)
        return f"{checked} of {len(question.rubric)} rubric lines checked on the curve's points"
    if question.type in ("short", "essay"):
        if question.options.get("auto"):
            return "automatic when every phrase is found, else a suggestion"
        return "read by a person" + (", with a suggestion" if any(c.phrases for c in question.rubric) else "")
    if any(item.key.kind == "text" for item in question.items):
        return "automatic; answers not in the key are listed to look at"
    return "automatic"


if __name__ == "__main__":
    sys.exit(main())
