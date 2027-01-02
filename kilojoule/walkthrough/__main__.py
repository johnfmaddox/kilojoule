"""``kilojoule walkthrough``: build walkthroughs, from notebooks or from Markdown files"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import WalkthroughError, build, themes
    from ._page import PAPERS

    parser = argparse.ArgumentParser(
        prog="kilojoule walkthrough",
        description="Build a solution's walkthrough: one page that shows it a step at a time, and plays. A notebook "
                    "says which step each of its lines belongs to, #[walkthrough=2]; a Markdown file has a heading for each step.")
    parser.add_argument("files", nargs="*", type=Path, metavar="FILE", help="a notebook (.ipynb) or a walkthrough's Markdown file (.md)")
    parser.add_argument("-o", "--output", type=Path,
                        help="a folder for the results, or the page's own name (.html); by default they go beside the file, or in "
                             "a problem folder's Solution")
    parser.add_argument("--gif", action="store_true", help="make a GIF of the steps too, for a README or a slide")
    parser.add_argument("--no-gif", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-pdf", action="store_true", help="leave out the PDF")
    parser.add_argument("--paper", choices=sorted(PAPERS), default="letter", help="the PDF's paper (default: letter)")
    parser.add_argument("--theme", help="the page's colors, in place of the ones the file or its course names")
    parser.add_argument("--list-themes", action="store_true", help="list the themes that come with kiloJoule")
    parser.add_argument("--browser", help="the path of Edge, Chrome or Chromium, which makes the PDF and the GIF")
    args = parser.parse_args(argv)
    if args.list_themes:
        for name, words in themes().items():
            print(f"{name:10} {words}")
        return 0
    if not args.files:
        parser.error("name a notebook or a Markdown file")
    if args.output and args.output.suffix.lower() == ".html" and len(args.files) > 1:
        parser.error("--output is one page's name, and there are several files; give a folder")
    failed = False
    for file in args.files:
        try:
            for made in build(file, args.output, pdf=not args.no_pdf, gif=args.gif and not args.no_gif, paper=args.paper,
                              theme=args.theme, browser=args.browser):
                print(f"{made}  ({made.stat().st_size / 1024:.0f} kB)")
        except (WalkthroughError, OSError) as error:
            print(error, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
