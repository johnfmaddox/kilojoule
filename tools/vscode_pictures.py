"""Take the VS Code extension's pictures of its Formulas, Properties and Plots views (vscode/images/)

    python tools/vscode_pictures.py --code PATH/TO/Code.exe [NAME ...]

Each picture is a view in use beside a notebook that has run. The notebooks
are run here first (with this Python, which needs kiloJoule's requirements
and ipykernel), so VS Code only shows them and needs no Jupyter extension.
Then a VS Code with its own settings and this checkout's extension opens
each one, the view is used through the window's debugging port as a person
would use it, and the window is photographed.

``--code`` is a portable copy of VS Code, as for tools/test_vscode.py. The
Python running this needs Playwright and Pillow besides. A window opens for
a minute or two: leave it alone until it closes.
"""

import argparse
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "vscode" / "images"
HEADER = 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup("{preset}", T="degC")'
SETTINGS = {
    "security.workspace.trust.enabled": False, "workbench.startupEditor": "none", "update.mode": "none",
    "telemetry.telemetryLevel": "off", "extensions.ignoreRecommendations": True, "workbench.tips.enabled": False,
    "workbench.colorTheme": "Default Light Modern", "window.zoomLevel": 0, "notebook.lineNumbers": "off",
    "workbench.activityBar.location": "default", "window.commandCenter": False, "chat.commandCenter.enabled": False,
    "workbench.layoutControl.enabled": False, "notebook.output.scrolling": False, "notebook.output.textLineLimit": 200,
    "workbench.statusBar.visible": False, "window.menuBarVisibility": "compact",
    "chat.disableAIFeatures": True, "workbench.secondarySideBar.defaultVisibility": "hidden",
    "window.titleBarStyle": "native", "window.customTitleBarVisibility": "never",  # its title says it's a test's window
}

#: each picture: its notebook's cells after the header (the last is the one the view writes), the cell
#: to show at the top, how much wider the side bar is made, and what's done in the view (JavaScript,
#: with $ for the page's elements by id, type() and choose() for its boxes, and wait())
PICTURES = {
    "formulas": {
        "notebook": "Rod in crossflow.ipynb", "preset": "heat transfer", "show": 2, "wider": 9,
        "cells": ['air = kj.realfluid.Properties("air")\nD = Quantity(25, "mm")\nV = Quantity(6, "m/s")\nT_f = Quantity(60, "degC")\np_atm = Quantity(1, "atm")',
                  '%%kilojoule\nRe_D = (V*D/air.nu(T=T_f, p=p_atm)).to("")\nPr = air.Pr(T=T_f, p=p_atm)',
                  "%%kilojoule\n# Churchill–Bernstein, from Churchill and Bernstein (1977)\nNubar_D = kj.formulas.churchill_bernstein(\n"
                  "    Re_D=Re_D,  # Reynolds number\n    Pr=Pr,      # Prandtl number\n)"],
        "use": """
          type($("words"), "cylinder cross flow");
          await wait("the search", () => $("results").children.length < 14 && $("results").children.length > 1);
          [...$("results").children].find(li => li.textContent.includes("Churchill")).click();
          await wait("the formula", () => $("about").textContent.includes("Churchill") && $("about").querySelector(".katex"));
        """,
    },
    "properties": {
        "notebook": "Steam turbine.ipynb", "preset": "thermo", "show": 1, "wider": 9,
        "cells": ['water = kj.realfluid.Properties("water")',
                  '%%kilojoule\np_1 = Quantity(3000, "kPa")\nT_1 = Quantity(400, "degC")\nh_1 = water.h(p=p_1, T=T_1)'],
        "use": """
          type($("words"), "water");
          await wait("water", () => $("about").textContent.includes("7732-18-5") && $("rows").querySelector("input"));
          choose($("rows").querySelectorAll("select")[0], "p");
          choose($("rows").querySelectorAll("select")[1], "T");
          type($("rows").querySelectorAll("input")[0], "3000");
          type($("rows").querySelectorAll("input")[2], "400");
          choose($("what"), "lookup");
          $("state").requestSubmit();
          await wait("the state", () => $("values").querySelector("table"));
        """,
    },
    "plots": {
        "notebook": "Rankine cycle.ipynb", "preset": "thermo", "show": 2, "wider": 9,
        "cells": ["water = kj.realfluid.Properties('Water')\np[1], x[1] = Quantity(10, 'kPa'), 0\nkj.states.fix(1, water)\n"
                  "p[2], s[2] = Quantity(3000, 'kPa'), s[1]\nkj.states.fix(2, water)\n"
                  "p[3], T[3] = p[2], Quantity(400, 'degC')\nkj.states.fix(3, water)\n"
                  "p[4], s[4] = p[1], s[3]\nkj.states.fix(4, water)\nkj.states.display()",
                  "Ts = water.Ts_diagram()\nfor i in [1, 2, 3, 4]:\n    Ts.plot_state(kj.states[i])"],
        "use": """
          await wait("the T-s diagram", () => $("options").querySelector('[data-field="states"]'));
          type($("options").querySelector('[data-field="states"]'), "1, 2, 3, 4");
          $("draw").click();
          await wait("the diagram", () => $("picture").querySelector("img")?.naturalWidth);
        """,
    },
}

#: `use`, run in the view's own page
USE = """async () => {
  const $ = id => document.getElementById(id);
  const type = (input, text) => { input.value = text; input.dispatchEvent(new Event("input")); };
  const choose = (select, value) => { select.value = value; select.dispatchEvent(new Event("change")); };
  const wait = async (what, test, seconds = 120) => {
    for (let i = 0; i < seconds * 5; i++) {
      if (await test()) return;
      await new Promise(r => setTimeout(r, 200));
    }
    throw new Error(`waited ${seconds} s for ${what}`);
  };
  await wait("the list", () => $("results")?.querySelectorAll("li:not(.group)").length > 5);
  %s
}"""


def run(path, cells):
    """Write a notebook of code cells with what each gives, as running it from the top does"""
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source) for source in cells])
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(notebook, path)


def frame_of(page, view, seconds=60):
    """The frame the view's page is in: a webview's own, inside the window"""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for frame in page.frames:
            try:
                if frame.evaluate(f"document.getElementById('results') !== null && document.title === {json.dumps(view)}"):
                    return frame
            except Exception:
                continue
        page.wait_for_timeout(300)
    raise SystemExit(f"The {view} view's page didn't open.")


def main():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="pictures to take (default: all)")
    parser.add_argument("--code", type=Path, required=True, help="VS Code's executable")
    parser.add_argument("--keep", action="store_true", help="leave the folder it worked in, and say where")
    args = parser.parse_args()
    names = args.names or list(PICTURES)
    folder = Path(tempfile.mkdtemp(prefix="kj-vscode-pictures-"))
    work = folder / "work"
    work.mkdir()
    os.environ["PYTHONPATH"] = str(ROOT)  # the notebooks' kernel, and the extension's Python
    for name in names:
        picture = PICTURES[name]
        run(work / picture["notebook"], [HEADER.format(preset=picture["preset"]), *picture["cells"]])
        print(f"ran {picture['notebook']}", flush=True)
    user = folder / "user" / "User"
    user.mkdir(parents=True)
    (user / "settings.json").write_text(json.dumps({**SETTINGS, "kilojoule.pythonPath": sys.executable}), encoding="utf-8")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VSCODE_", "ELECTRON_"))}
    env.update(KJ_PICTURES=str(folder), PYTHONPATH=str(ROOT), KILOJOULE_CONFIG_DIR=str(folder / "config"))
    code = subprocess.Popen(
        [str(args.code), str(work), f"--user-data-dir={folder / 'user'}", f"--extensions-dir={folder / 'extensions'}",
         f"--extensionDevelopmentPath={ROOT / 'vscode'}", f"--extensionTestsPath={ROOT / 'tools' / 'vscode_pictures.js'}",
         f"--remote-debugging-port={port}", "--skip-welcome", "--skip-release-notes", "--no-sandbox", "--disable-updates"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with sync_playwright() as playwright:
            browser = None
            for _ in range(120):
                try:
                    browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                    break
                except Exception:
                    time.sleep(0.5)
            if browser is None:
                raise SystemExit("VS Code didn't open its debugging port.")
            page = next(p for context in browser.contexts for p in context.pages)
            # a window of one size whatever the screen's, and sharp
            page.context.new_cdp_session(page).send("Emulation.setDeviceMetricsOverride", {
                "width": 0, "height": 0, "deviceScaleFactor": 1.5, "mobile": False})  # sharp, at the window's own size
            IMAGES.mkdir(exist_ok=True)
            for count, name in enumerate([names[0], *names]):  # (the first is taken twice: the window settles into its size)
                picture = PICTURES[name]
                (folder / "next.json").write_text(json.dumps({"notebook": picture["notebook"], "view": name, "show": picture["show"],
                                                              "wider": picture["wider"]}), encoding="utf-8")
                ready = folder / "ready"
                for _ in range(600):
                    if ready.exists():
                        break
                    time.sleep(0.2)
                said = ready.read_text(encoding="utf-8") if ready.exists() else "VS Code didn't answer"
                ready.unlink(missing_ok=True)
                if said != "ok":
                    raise SystemExit(f"{name}: {said}")
                frame = frame_of(page, PICTURES[name].get("title", name.capitalize()))
                frame.evaluate(USE % picture["use"])
                page.wait_for_timeout(6000)
                if not count:
                    continue
                shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                shot.quantize(colors=128, dither=Image.Dither.NONE).save(IMAGES / f"{name}.png", optimize=True)
                print(f"{name}: {IMAGES / f'{name}.png'}", flush=True)
            (folder / "next.json").write_text('{"quit": true}', encoding="utf-8")
            time.sleep(1)
    finally:
        code.terminate()
        if args.keep:
            print(f"kept: {folder}")
        else:
            shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
