"""``kilojoule formulas``: check formula sets, or write their docs

- ``validate [PATH ...]``: with no path, check every set kiloJoule finds
  from the working folder; with paths, the sets in each folder. Exits
  with 1 if anything is wrong.
- ``docs OUT [PATH ...]``: write a Markdown page for each set, and an
  index, into the folder OUT: every set found, or those in each PATH.
"""

from __future__ import annotations

import argparse
import sys

from . import ids, validate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kilojoule formulas",
                                     description="Check kiloJoule formula sets, or write their docs.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check formula files, examples included")
    check.add_argument("paths", nargs="*", help="folders of formula sets (default: every set found)")
    docs = commands.add_parser("docs", help="write a Markdown page for each set, and an index")
    docs.add_argument("out", help="the folder to write the pages into")
    docs.add_argument("paths", nargs="*", help="folders of formula sets (default: every set found)")
    args = parser.parse_args(argv)
    if args.command == "docs":
        return _docs(args.out, args.paths)

    messages = []
    if args.paths:
        for path in args.paths:
            messages += validate(path)
    else:
        messages = validate()
        print(f"{len(ids())} formulas found")
    for message in messages:
        print(message)
    print("no problems" if not messages else f"{len(messages)} problem(s)")
    return 1 if messages else 0


def _docs(out, paths):
    from pathlib import Path

    from . import sets
    from ._docs import write
    from ._sets import collect, library, link

    if paths:
        read, problems, extends = collect([("checked", Path(path), Path(path).name) for path in paths])
        # extends files find their formulas here, or in the sets loaded
        problems += link(read, extends, lambda name, given: library._find(name, {**library.sets(), **given}))
        for file, message in problems:
            print(f"{file}: {message} (skipped)")
        found = list(read.values())
    else:
        found = list(sets().values())
    written = write(out, found)
    print(f"{len(found)} set(s); {len(written)} page(s) written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
