"""``python -m kilojoule.formulas validate [PATH ...]``: check formula sets

With no path it checks every set kiloJoule finds from the working
folder; with paths, the sets in each folder. Exits with 1 if anything
is wrong.
"""

import argparse
import sys

from . import ids, validate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kilojoule.formulas",
                                     description="Check kiloJoule formula sets.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check formula files, examples included")
    check.add_argument("paths", nargs="*", help="folders of formula sets (default: every set found)")
    args = parser.parse_args(argv)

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


if __name__ == "__main__":
    sys.exit(main())
