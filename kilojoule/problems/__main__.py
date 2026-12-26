"""``python -m kilojoule.problems``: problem banks from a terminal
(roadmap feature 22)

::

    python -m kilojoule.problems list [--bank HT]
    python -m kilojoule.problems search cylinder crossflow [--where geometry="circular cylinder"] [--kind exam]
    python -m kilojoule.problems show HT-0142
    python -m kilojoule.problems search --unused-since fa25 --course ME321 --kind exam
    python -m kilojoule.problems new FOLDER [--bank BANK] [--title TITLE] [--kind exam] [--renumber]
    python -m kilojoule.problems used HT-0142 --course ME321 --term sp23 --assignment "Exam 1" --kind exam
    python -m kilojoule.problems validate [--strict]
    python -m kilojoule.problems banks
    python -m kilojoule.problems check HT-0142 [--versions 30] [--no-sensitivity]
    python -m kilojoule.problems salt [FOLDER]
"""

from __future__ import annotations

import argparse
import sys
import warnings

from . import _library, all, banks, new_problem, record_use, search, validate
from ._vary import VaryError, check_versions, make_salt
from ._bank import KINDS, USE_KINDS, ProblemFileWarning, Term, roots


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m kilojoule.problems",
                                     description="Find, list and register problems in problem banks.")
    parser.add_argument("--from", dest="start", metavar="FOLDER",
                        help="look for kilojoule.toml from this folder (default: the working folder)")
    commands = parser.add_subparsers(dest="command", required=True)

    show_list = commands.add_parser("list", help="list every problem")
    show_list.add_argument("--bank", help="only this bank's (its prefix)")

    find = commands.add_parser("search", help="find problems by words and facets")
    find.add_argument("words", nargs="*", help="words to find in the ID, title, description, topics, facets "
                                               "or formulas")
    find.add_argument("--where", action="append", default=[], metavar="FACET=VALUE",
                      help="a facet's value (repeat for more); also topic=, formula=, bank=, author=, "
                           "license=, origin=, course=, term=, public=")
    find.add_argument("--kind", choices=KINDS)
    find.add_argument("--unused-since", metavar="TERM",
                      help="only problems not used in this term or after (sp23, Fall 2025); 'ever' for never used")
    find.add_argument("--course", action="append", default=[],
                      help="with --unused-since: not used in this course (repeat for more; default: any course)")

    show = commands.add_parser("show", help="show a problem")
    show.add_argument("id")

    new = commands.add_parser("new", help="give a problem folder an ID (writes its problem.toml)")
    new.add_argument("folder", nargs="+", help="problem folders, in the bank's order")
    new.add_argument("--bank", help="the bank's folder (default: the nearest folder above with a bank.toml)")
    new.add_argument("--title", help="its title (default: the solution's first heading)")
    new.add_argument("--kind", action="append", default=[], choices=KINDS, help="what it suits (repeat for more)")
    new.add_argument("--renumber", action="store_true", help="give a problem with an ID a new one")

    used = commands.add_parser("used", help="record that a problem was used (adds [[used]] to its problem.toml)")
    used.add_argument("id", nargs="+", help="problem IDs (or problem folders)")
    used.add_argument("--course", required=True, help="ME321")
    used.add_argument("--term", required=True, help="sp23, su26, Fall 2026 ...")
    used.add_argument("--assignment", "--as", default="", help='what in: "Exam 1", "Exam 1, P2", "HW 3"')
    used.add_argument("--kind", default="", choices=USE_KINDS)
    used.add_argument("--version", default="", help="the version given (A, B, ...)")
    used.add_argument("--date", help="the day it was given, 2023-02-15")
    used.add_argument("--solutions", action="store_true", help="its solution was handed out too")
    used.add_argument("--public", action="store_true", help="posted publicly, not only to the class")
    used.add_argument("--instructor", default="", help="who used it, if not its author")
    used.add_argument("--note", default="")

    check = commands.add_parser("validate", help="check every bank's files")
    check.add_argument("--strict", action="store_true",
                       help="also list problems that don't give their authors, license or provenance")
    commands.add_parser("banks", help="list the banks found, and where they're looked for")

    versions = commands.add_parser("check", help="draw versions of a problem, run them and report the draws "
                                                 "rejected and why (D132)")
    versions.add_argument("problem", help="its ID, or its folder")
    versions.add_argument("--versions", type=int, default=10, metavar="N",
                          help="how many versions to draw, B onward (default: 10)")
    versions.add_argument("--no-sensitivity", action="store_true",
                          help="don't vary each given alone to see whether it changes an answer")
    versions.add_argument("--kernel", help="the kernel to run them in (default: the notebook's)")
    versions.add_argument("--timeout", type=int, default=600, help="seconds a cell may take (default: 600)")
    salt = commands.add_parser("salt", help="make the salt versions are drawn with (.kilojoule-salt), "
                                            "unless the folder or one above it has one")
    salt.add_argument("folder", nargs="?", default=".", help="the course folder (default: the working folder)")
    return parser


def _plain_output():
    """Print what the terminal can't show as ``?`` rather than fail, and
    mark variants with ``->`` where it can't show ``↳`` (Windows code
    pages, output piped to a file)"""
    from . import _bank

    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or "utf-8"
        try:
            _bank.VARIANT_MARK.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            if stream is sys.stdout:
                _bank.VARIANT_MARK = "->"
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")


def main(argv=None) -> int:
    _plain_output()
    args = _parser().parse_args(argv)
    if args.command == "validate":
        issues = validate(args.start, strict=args.strict)
        for path, message in issues:
            print(f"{path}: {message}" if path else message)
        count = len(all())
        print(f"{len(issues)} problem(s) found; {count} problem(s) in {len(banks())} bank(s)")
        return 1 if issues else 0
    if args.command == "salt":
        path, made = make_salt(args.folder)
        print(f"{'made' if made else 'found'} {path}: keep it out of published files")
        return 0
    if args.command == "new":
        if args.title and len(args.folder) > 1:
            print("--title goes with one folder", file=sys.stderr)
            return 2
        status = 0
        for folder in args.folder:
            try:
                made = new_problem(folder, bank=args.bank, title=args.title, kind=args.kind,
                                   renumber=args.renumber)
            except ValueError as error:
                print(f"{folder}: {error}", file=sys.stderr)
                status = 1
                continue
            print(f"{made.id}  {made.title}  ({made.file})")
        return status

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ProblemFileWarning)
        _library.reload(args.start)
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    if args.command == "check":
        try:
            report = check_versions(args.problem, args.versions, sensitivity=not args.no_sensitivity,
                                    kernel_name=args.kernel, timeout=args.timeout)
        except (KeyError, VaryError, ValueError) as error:
            print(f"{args.problem}: {error.args[0] if error.args else error}", file=sys.stderr)
            return 1
        print(report)
        return 1 if any(not v.ok for v in report.versions) else 0
    if args.command == "banks":
        found = banks()
        for bank in found.values():
            print(f"{bank.prefix}  {bank.title}  ({bank.place}: {bank.path})")
        if not found:
            print("(no banks found)")
        print("Looked in:")
        for place, folder, what in roots(args.start):
            print(f"  {place}: {folder if folder is not None else what}")
        return 0
    if args.command == "show":
        try:
            print(_library.get(args.id))
        except KeyError as error:
            print(error.args[0], file=sys.stderr)
            return 1
        variants = _library.variants(_library.get(args.id).id)
        if variants:
            print("  variants: " + ", ".join(f"{p.id} {p.title}" for p in variants))
        return 0
    if args.command == "list":
        found = all()
        if args.bank:
            found = found.where(bank=args.bank)
        print(found)
        return 0
    if args.command == "used":
        status = 0
        for pid in args.id:
            try:
                use = record_use(pid, args.course, args.term, args.assignment, args.kind, args.version, args.date,
                                 args.solutions, args.public, args.instructor, args.note)
            except (KeyError, ValueError) as error:
                print(f"{pid}: {error.args[0] if error.args else error}", file=sys.stderr)
                status = 1
                continue
            print(f"{pid}: {'recorded' if use else 'recorded already'}: "
                  f"{use or (args.course + ' ' + str(Term.parse(args.term)))}")
        return status
    conditions = {}
    for item in args.where:
        name, sep, value = item.partition("=")
        if not sep:
            print(f"--where {item!r}: write FACET=VALUE", file=sys.stderr)
            return 2
        conditions.setdefault(name.strip(), []).append(value.strip().strip('"'))
    if args.kind:
        conditions["kind"] = args.kind
    try:
        found = search(" ".join(args.words), **conditions)
        if args.unused_since:
            since = None if args.unused_since.strip().lower() == "ever" else args.unused_since
            found = found.unused(since, args.course or None)
        elif args.course:
            print("--course goes with --unused-since; to find problems used in a course: --where course=ME321",
                  file=sys.stderr)
            return 2
        print(found)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
