"""Take the JupyterLab extension's pictures (jupyterlab/images/), each of a view in use beside a notebook

    python tools/lab_pictures.py --jupyter PATH/TO/jupyter [NAME ...]

It starts a JupyterLab server as tools/test_lab.py does, with this
checkout's extension and kiloJoule, and for each picture opens a notebook,
uses the view as a person would, runs the cells and photographs the window:

- ``formulas``: a search, and the formula it found inserted and calculated;
- ``properties``: a substance found, a state of it looked up in the view,
  and the lookup inserted and run;
- ``plots``: a T-s diagram drawn in the view with the notebook's states
  marked, and the cell that draws it in the notebook.

Take them again when the views or the notebooks' look change. ``--jupyter``
and what the Python running this needs are as for tools/test_lab.py, with
Pillow besides.
"""

import argparse
import io
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_lab  # noqa: E402

IMAGES = ROOT / "jupyterlab" / "images"
HEADER = 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup("{preset}", T="degC")'

#: what every picture's page starts with: its view and its notebook at hand, the file browser folded away,
#: and the side bar given the room `wide` says (the notebook's width over the side bar's)
START = """async ([view, wide]) => {
  window.wait = async (what, test, seconds = 120) => {
    for (let i = 0; i < seconds * 5; i++) {
      if (await test()) return;
      await new Promise(r => setTimeout(r, 200));
    }
    throw new Error(`waited ${seconds} s for ${what}`);
  };
  const session = window.kjLab.session, app = session.app;
  await wait("the notebook", () => app.shell.currentWidget?.content?.widgets?.length);
  const panel = app.shell.currentWidget;
  await panel.sessionContext.ready;
  window.app = app;
  window.notebook = panel.content;
  window.view = session.pages.find(p => p.page.id === view);
  window.$ = id => window.view.node.querySelector("#" + id);
  window.type = (input, text) => { input.value = text; input.dispatchEvent(new Event("input")); };
  window.choose = (select, value) => { select.value = value; select.dispatchEvent(new Event("change")); };
  window.runAll = async () => {
    await app.commands.execute("notebook:run-all-cells");
    await wait("the cells", () => notebook.widgets.every(c => c.model.type !== "code" || !c.model.sharedModel.getSource().trim() || c.model.executionCount), 300);
  };
  app.shell.collapseLeft();
  await app.commands.execute(`kilojoule:${view}`);
  app.shell._hsplitPanel.setRelativeSizes([0, wide, 1]);
  await wait("the list", () => $("results").querySelectorAll("li:not(.group)").length > 5);
}"""

PICTURES = {
    "formulas": {
        "notebook": "Rod in crossflow.ipynb", "preset": "heat transfer", "wide": 2.05,
        "cells": ['air = kj.realfluid.Properties("air")\nD = Quantity(25, "mm")\nV = Quantity(6, "m/s")\nT_f = Quantity(60, "degC")\np_atm = Quantity(1, "atm")',
                  '%%kilojoule\nRe_D = (V*D/air.kinematic_viscosity(temperature=T_f, pressure=p_atm)).to("")\nPr = air.prandtl_number(temperature=T_f, pressure=p_atm)'],
        "use": """async () => {
          type($("words"), "cylinder cross flow");
          await wait("the search", () => $("results").children.length < 14 && $("results").children.length > 1, 30);
          [...$("results").children].find(li => li.textContent.includes("Churchill")).click();
          await wait("the formula", () => $("about").textContent.includes("Churchill") && $("about").querySelector("mjx-container"), 30);
          notebook.activeCellIndex = notebook.widgets.length - 1;
          $("insert").click();
          await wait("its cell", () => notebook.widgets.length === 4, 30);
        }""",
        "show": 2,
    },
    "properties": {
        "notebook": "Steam turbine.ipynb", "preset": "thermo", "wide": 1.75,
        "cells": [],
        "use": """async () => {
          type($("words"), "water");
          await wait("water", () => $("about").textContent.includes("7732-18-5") && $("rows").querySelector("input"), 30);
          const inputs = () => [...$("rows").querySelectorAll("input")];
          choose($("rows").querySelectorAll("select")[0], "pressure");
          choose($("rows").querySelectorAll("select")[1], "temperature");
          type(inputs()[0], "3000");
          type(inputs()[2], "400");
          $("state").requestSubmit();
          await wait("the state", () => $("values").querySelector("table"), 120);
          notebook.activeCellIndex = notebook.widgets.length - 1;
          choose($("what"), "load");
          $("insert").click();
          await wait("the cell that loads it", () => notebook.widgets.length === 2, 30);
          choose($("what"), "lookup");
          $("insert").click();
          await wait("the lookup", () => notebook.widgets.length === 3, 30);
        }""",
        "show": 1,
    },
    "plots": {
        "notebook": "Rankine cycle.ipynb", "preset": "thermo", "wide": 1.75,
        "cells": ["water = kj.realfluid.Properties('Water')\npressure[1], quality[1] = Quantity(10, 'kPa'), 0\nkj.states.fix(1, water)\n"
                  "pressure[2], specific_entropy[2] = Quantity(3000, 'kPa'), specific_entropy[1]\nkj.states.fix(2, water)\n"
                  "pressure[3], temperature[3] = pressure[2], Quantity(400, 'degC')\nkj.states.fix(3, water)\n"
                  "pressure[4], specific_entropy[4] = pressure[1], specific_entropy[3]\nkj.states.fix(4, water)\nkj.states.display()"],
        "before": "runAll",
        "use": """async () => {
          await wait("the T-s diagram", () => $("options").querySelector('[data-field="states"]'), 30);
          type($("options").querySelector('[data-field="states"]'), "1, 2, 3, 4");
          $("draw").click();
          await wait("the diagram", () => $("picture").querySelector("img")?.naturalWidth, 180);
          notebook.activeCellIndex = notebook.widgets.length - 1;
          $("insert").click();
          await wait("its cell", () => notebook.widgets.length === 3, 30);
        }""",
        "show": 2,
    },
}


def take(page, address, name, picture, work):
    """One picture: the bytes of a PNG"""
    (work / picture["notebook"]).write_text(
        test_lab.notebook([HEADER.format(preset=picture["preset"]), *picture["cells"]]), encoding="utf-8")
    page.goto(f"{address}/lab/workspaces/{name}/tree/{picture['notebook'].replace(' ', '%20')}")
    page.wait_for_function("window.kjLab !== undefined", timeout=120_000)
    page.evaluate(START, [name, picture["wide"]])
    if picture.get("before") == "runAll":  # the view reads what the notebook has
        page.evaluate("runAll()")
    page.evaluate(picture["use"])
    page.wait_for_timeout(500)
    for _ in range(2):  # the Tab stops, then the cell
        page.keyboard.press("Escape")
    page.evaluate("runAll()")
    page.wait_for_function("!document.querySelector('.jp-Notebook mjx-container, .jp-Notebook img') || true")
    page.wait_for_timeout(2500)
    # the cell the view wrote, in sight with what it gives
    page.evaluate(f"""() => {{ notebook.activeCellIndex = notebook.widgets.length - 1;
      notebook.widgets[{picture["show"]}].node.scrollIntoView({{ block: "start" }}); }}""")
    page.wait_for_timeout(1500)
    page.mouse.move(600, 795)
    return page.screenshot()


def main():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="pictures to take (default: all)")
    parser.add_argument("--jupyter", type=Path, required=True, help="the jupyter of a Python with JupyterLab")
    args = parser.parse_args()
    folder = Path(tempfile.mkdtemp(prefix="kj-lab-"))
    (folder / "work").mkdir()
    server, address = test_lab.serve(args.jupyter, folder)
    IMAGES.mkdir(exist_ok=True)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for name in args.names or PICTURES:
                page = browser.new_context(viewport={"width": 1340, "height": 800}, device_scale_factor=1.5).new_page()
                page.set_default_timeout(300_000)
                shot = Image.open(io.BytesIO(take(page, address, name, PICTURES[name], folder / "work"))).convert("RGB")
                # a few colors are all a window has: a third of the size
                shot.quantize(colors=128, dither=Image.Dither.NONE).save(IMAGES / f"{name}.png", optimize=True)
                print(f"{name}: {IMAGES / f'{name}.png'}", flush=True)
                page.context.close()
            browser.close()
    finally:
        server.terminate()
        shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
