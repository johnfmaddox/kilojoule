"""Build the docs' walkthroughs: docs/walkthroughs, each as a page, a GIF and a PDF

    python tools/build_walkthrough.py [FILE ...] [-o FOLDER] [--no-gif] [--no-pdf]
                                      [--paper letter|a4] [--theme NAME] [--browser PATH]

The builder is a part of kiloJoule (kilojoule/walkthrough), and for any
other walkthrough ``kilojoule walkthrough FILE`` is its command. This is the
same command with the docs' folders, and with the GIF made too, for this
checkout's kiloJoule whichever one is installed.

``import build_walkthrough`` gives the builder's own module,
``kilojoule.walkthrough._page``, with SOURCES, BUILT and ROOT in it: where
this checkout has its walkthroughs, and the pages built from them.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kilojoule.walkthrough import _page  # noqa: E402

_page.ROOT = ROOT
_page.SOURCES = ROOT / "docs" / "walkthroughs"
_page.BUILT = ROOT / "docs" / "_static" / "walkthroughs"

if __name__ == "__main__":
    from kilojoule.walkthrough.__main__ import main

    asked = sys.argv[1:]
    options = [] if "--no-gif" in asked or "--gif" in asked else ["--gif"]
    if not {"-o", "--output"} & set(asked) and not any(word.startswith("--output=") for word in asked):
        options += ["--output", str(_page.BUILT)]
    if not any(word.endswith((".md", ".ipynb")) for word in asked):
        options += map(str, sorted([*_page.SOURCES.glob("*.md"), *_page.SOURCES.glob("*.ipynb")]))
    sys.exit(main([*asked, *options]))

sys.modules[__name__] = _page
