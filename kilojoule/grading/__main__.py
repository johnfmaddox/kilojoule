"""Grading an assignment, step by step (docs/grading.md)::

    python -m kilojoule.grading new ASSIGNMENT [FOLDER] [--students FILE]
    python -m kilojoule.grading [status] [FOLDER]
    python -m kilojoule.grading STEP [FOLDER]

STEP is sort, check, sheet, score, combine, packets, fill, return or link.
FOLDER is the one with grading.toml, or one inside it (default: this one).
"""

from __future__ import annotations

import argparse
import sys

from . import STEPS, GradingError, new_grading, run
from ._status import status_text


def _some(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("1 or more")
    return n


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] not in STEPS and argv[0] not in ("new", "status", "-h", "--help")):
        argv = ["status", *argv]
    parser = argparse.ArgumentParser(prog="python -m kilojoule.grading", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="step", required=True, metavar="STEP")
    new = commands.add_parser("new", help="start a grading folder")
    new.add_argument("assignment", help="the assignment file, or a problem's folder")
    new.add_argument("folder", nargs="?", default=".")
    new.add_argument("--students", help="the class list: names one a line, or a CSV file with a name column")
    commands.add_parser("status", help="how each step stands").add_argument("folder", nargs="?", default=".")
    for name, step in STEPS.items():
        command = commands.add_parser(name, help=" ".join(step.__doc__.split()))
        command.add_argument("folder", nargs="?", default=".")
        if name in ("check", "combine"):
            command.add_argument("--again", action="store_true", help="do them all, not only new and changed work")
        if name == "combine":
            command.add_argument("--jobs", type=_some, metavar="N",
                                 help="how many PDFs to make at once (default: one for every two processors, up to 6)")
    args = parser.parse_args(argv)
    try:
        if args.step == "new":
            print(f"Wrote {new_grading(args.assignment, args.folder, args.students)}")
        elif args.step == "status":
            print(status_text(args.folder))
        else:
            options = {"again": args.again, "tell": lambda line: print(line, flush=True)} if "again" in args else {}
            if args.step == "combine":
                options["jobs"] = args.jobs
            print(run(args.step, args.folder, **options).report())
    except (GradingError, ImportError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
