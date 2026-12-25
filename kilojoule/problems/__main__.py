"""``python -m kilojoule.problems``: problem banks from a terminal
(roadmap feature 22)

::

    python -m kilojoule.problems list [--bank HT]
    python -m kilojoule.problems search cylinder crossflow [--where geometry="circular cylinder"] [--kind exam]
    python -m kilojoule.problems show HT-0142
    python -m kilojoule.problems new FOLDER [--bank BANK] [--title TITLE] [--kind exam] [--renumber]
    python -m kilojoule.problems validate
    python -m kilojoule.problems banks
"""

from __future__ import annotations

import argparse
import sys
import warnings

from . import _library, all, banks, new_problem, search, validate
from ._bank import KINDS, ProblemFileWarning, roots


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
                      help="a facet's value (repeat for more); also topic=, formula=, bank=")
    find.add_argument("--kind", choices=KINDS)

    show = commands.add_parser("show", help="show a problem")
    show.add_argument("id")

    new = commands.add_parser("new", help="give a problem folder an ID (writes Solution/problem.toml)")
    new.add_argument("folder", nargs="+", help="problem folders, in the bank's order")
    new.add_argument("--bank", help="the bank's folder (default: the nearest folder above with a bank.toml)")
    new.add_argument("--title", help="its title (default: the solution's first heading)")
    new.add_argument("--kind", action="append", default=[], choices=KINDS, help="what it suits (repeat for more)")
    new.add_argument("--renumber", action="store_true", help="give a problem with an ID a new one")

    commands.add_parser("validate", help="check every bank's files")
    commands.add_parser("banks", help="list the banks found, and where they're looked for")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate":
        issues = validate(args.start)
        for path, message in issues:
            print(f"{path}: {message}" if path else message)
        count = len(all())
        print(f"{len(issues)} problem(s) found; {count} problem(s) in {len(banks())} bank(s)")
        return 1 if issues else 0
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
        print(search(" ".join(args.words), **conditions))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
