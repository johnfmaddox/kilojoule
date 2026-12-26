"""Run the notebooks of the site tools/build_lite.py made, in a browser, and say how each cell went

    python tools/test_lite.py [--site FOLDER] [--only TEXT] [--browser chromium|firefox|webkit]

Needs Playwright with a browser (``pip install playwright``, ``playwright
install chromium``) and the network, since the site takes Pyodide from its
CDN. The notebook with real fluids takes a few minutes.
"""

import argparse
import functools
import http.server
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent

#: opens nothing itself: waits for the notebook the address names, runs it, gives its cells
RUN = """async () => {
  const app = window.jupyterapp;
  let panel;
  for (let i = 0; i < 600 && !(panel && panel.content && panel.sessionContext); i++) {
    await new Promise(r => setTimeout(r, 200));
    panel = app.shell.currentWidget;
  }
  await panel.context.ready;
  await panel.sessionContext.ready;
  await app.commands.execute('notebook:run-all-cells');
  return panel.content.model.toJSON().cells;
}"""


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(site):
    """A web server for the folder `site`, on a free port of this machine"""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def problems(cells):
    """What went wrong in a run notebook's cells, as lines of text"""
    found = []
    for number, cell in enumerate(cells, 1):
        if cell["cell_type"] != "code":
            continue
        if cell.get("execution_count") is None:
            found.append(f"cell {number} didn't run")
        for output in cell.get("outputs", []):
            if output["output_type"] == "error":
                found.append(f"cell {number}: {output['ename']}: {output['evalue']}")
            if output["output_type"] == "stream" and "Warning" in "".join(output["text"]):
                found.append(f"cell {number} warned: {''.join(output['text']).strip()[:200]}")
            text = "".join(output.get("data", {}).get("text/markdown", []))
            if "Math input error" in text:
                found.append(f"cell {number}: math that doesn't draw")
    return found


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--site", type=Path, default=ROOT / "dist" / "lite")
    parser.add_argument("--only", default="", help="notebooks with this in their names")
    parser.add_argument("--browser", default="chromium")
    parser.add_argument("--keep", type=Path, help="a folder for each notebook as it ran, and a picture of it")
    args = parser.parse_args()
    names = sorted(f.name for f in (args.site / "files").glob("*.ipynb") if args.only in f.name)
    server = serve(args.site)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    failed = 0
    with sync_playwright() as playwright:
        browser = getattr(playwright, args.browser).launch()
        for name in names:
            page = browser.new_context(viewport={"width": 1200, "height": 1600}).new_page()
            page.set_default_timeout(900_000)
            start = time.monotonic()
            page.goto(f"{address}/lab/index.html?path={quote(name)}")
            page.wait_for_function("window.jupyterapp !== undefined")
            cells = page.evaluate(RUN)
            found = problems(cells)
            failed += bool(found)
            print(f"{'FAILED' if found else 'ok':7}{name} ({time.monotonic() - start:.0f} s)", flush=True)
            for line in found:
                print("       " + line)
            if args.keep:
                args.keep.mkdir(parents=True, exist_ok=True)
                (args.keep / name).write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4,
                                                          "nbformat_minor": 5}), encoding="utf-8")
                page.screenshot(path=args.keep / (Path(name).stem + ".png"))
            page.context.close()
        browser.close()
    server.shutdown()
    return 1 if failed or not names else 0


if __name__ == "__main__":
    sys.exit(main())
