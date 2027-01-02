"""Take the VS Code extension's pictures of its views in use (vscode/images/)

    python tools/vscode_pictures.py --code PATH/TO/Code.exe [NAME ...]

Each picture is a view in use beside a notebook that has run. The notebooks
are run here first (with this Python, which needs kiloJoule's requirements
and ipykernel), so VS Code only shows them and needs no Jupyter extension.
Then a VS Code with its own settings and this checkout's extension opens
each one, the view is used through the window's debugging port as a person
would use it, and the window is photographed. The Homework view's notebook is
in a course folder made for it, whose files are got and checked by the
commands the view's own steps run (uv and git are needed for that one).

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
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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
    "git.enabled": False,  # no count of the made course's files on the side bar
    "window.titleBarStyle": "native", "window.customTitleBarVisibility": "never",  # its title says it's a test's window
}

#: each picture: its notebook's cells after the header (the last is the one the view writes), the cell
#: to show at the top, how much wider the side bar is made, and what's done in the view (JavaScript,
#: with $ for the page's elements by id, type() and choose() for its boxes, and wait()), or, for a view
#: that is a list and not a page, the words it has to show (says). course: the notebook is a course's homework,
#: with the answers it can check
PICTURES = {
    "formulas": {
        "notebook": "Rod in crossflow.ipynb", "preset": "heat transfer", "show": 2, "wider": 9,
        "cells": ['air = kj.realfluid.Properties("air")\nD = Quantity(25, "mm")\nV = Quantity(6, "m/s")\nT_f = Quantity(60, "degC")\np_atm = Quantity(1, "atm")',
                  '%%kilojoule\nRe_D = (V*D/air.kinematic_viscosity(temperature=T_f, pressure=p_atm)).to("")\nPr = air.prandtl_number(temperature=T_f, pressure=p_atm)',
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
                  '%%kilojoule\np_1 = Quantity(3000, "kPa")\nT_1 = Quantity(400, "degC")\nh_1 = water.specific_enthalpy(pressure=p_1, temperature=T_1)'],
        "use": """
          type($("words"), "water");
          await wait("water", () => $("about").textContent.includes("7732-18-5") && $("rows").querySelector("input"));
          choose($("rows").querySelectorAll("select")[0], "pressure");
          choose($("rows").querySelectorAll("select")[1], "temperature");
          type($("rows").querySelectorAll("input")[0], "3000");
          type($("rows").querySelectorAll("input")[2], "400");
          choose($("what"), "lookup");
          $("state").requestSubmit();
          await wait("the state", () => $("values").querySelector("table"));
        """,
    },
    "plots": {
        "notebook": "Rankine cycle.ipynb", "preset": "thermo", "show": 2, "wider": 9,
        "cells": ["water = kj.realfluid.Properties('Water')\npressure[1], quality[1] = Quantity(10, 'kPa'), 0\nkj.states.fix(1, water)\n"
                  "pressure[2], specific_entropy[2] = Quantity(3000, 'kPa'), specific_entropy[1]\nkj.states.fix(2, water)\n"
                  "pressure[3], temperature[3] = pressure[2], Quantity(400, 'degC')\nkj.states.fix(3, water)\n"
                  "pressure[4], specific_entropy[4] = pressure[1], specific_entropy[3]\nkj.states.fix(4, water)\nkj.states.display()",
                  "Ts = water.Ts_diagram()\nfor i in [1, 2, 3, 4]:\n    Ts.plot_state(kj.states[i])"],
        "use": """
          await wait("the T-s diagram", () => $("options").querySelector('[data-field="states"]'));
          type($("options").querySelector('[data-field="states"]'), "1, 2, 3, 4");
          $("draw").click();
          await wait("the diagram", () => $("picture").querySelector("img")?.naturalWidth);
        """,
    },
    "snippets": {
        "notebook": "Rankine cycle, drawn.ipynb", "preset": "thermo", "show": 2, "wider": 9,
        "cells": ["water = kj.realfluid.Properties('Water')\npressure[1], quality[1] = Quantity(10, 'kPa'), 0\nkj.states.fix(1, water)\n"
                  "pressure[2], specific_entropy[2] = Quantity(3000, 'kPa'), specific_entropy[1]\nkj.states.fix(2, water)\n"
                  "pressure[3], temperature[3] = pressure[2], Quantity(400, 'degC')\nkj.states.fix(3, water)\n"
                  "h_4s = water.specific_enthalpy(pressure=pressure[1], specific_entropy=specific_entropy[3])\n"
                  "pressure[4], specific_enthalpy[4] = pressure[1], specific_enthalpy[3] - 0.85*(specific_enthalpy[3] - h_4s)\nkj.states.fix(4, water)\nkj.states.display()",
                  "Ts = water.Ts_diagram()\nfor i in [1, 2, 3, 4]:\n    Ts.plot_state(kj.states[i])\n"
                  "Ts.plot_process(kj.states[1], kj.states[2], path='isentropic')\n"
                  "Ts.plot_process(kj.states[2], kj.states[3], path='isobaric')\n"
                  "Ts.plot_process(kj.states[3], kj.states[4], path='nonideal')\n"
                  "Ts.plot_process(kj.states[4], kj.states[1], path='isobaric');"],
        "use": """
          const row = [...$("results").children].find(li => li.textContent.includes("T-s diagram of a cycle"));
          row.click();
          await wait("the snippet", () => $("about").querySelector("img")?.naturalWidth);
          row.scrollIntoView({ block: "center" });
        """,
    },
    "homework": {
        "notebook": "Heat Transfer/Homework 3/Fin/Fin.ipynb", "preset": "heat transfer", "show": 4, "wider": 9,
        "cells": ['D = Quantity(5, "mm")\nL = Quantity(40, "mm")\nk_Al = Quantity(180, "W/m/K")\nh_air = Quantity(35, "W/m^2/K")\n'
                  'T_b = Quantity(85, "degC")\nT_inf = Quantity(20, "degC")',
                  '%%kilojoule\n"#### (a) Fin parameter"\nm = ((4*h_air/(k_Al*D))**(1/2)).to("1/m")',
                  '%%kilojoule\n"#### (b) Heat rate"\nq_f = (h_air*pi*D*L*(T_b - T_inf)*tanh(m*L)/(m*L)).to("W")',
                  '%%kilojoule\n"#### (c) Fin efficiency"\neta_f = (tanh(m*L)/(m*L)).to("")',
                  'kj.check_solutions(["m", "q_f", "eta_f"])'],
        "course": ["m", "q_f", "eta_f"],
        "says": ["Set up the software", "Get the latest files", "3 of 3 right", "Make the files to turn in", "Show the files"],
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

    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source) for source in cells])
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(notebook, path)


def hand_out(work, picture):
    """A course folder as a student has it, with the picture's notebook in it, worked: cloned from its
    instructor's repository, its software installed, its files up to date, and the notebook checked and exported"""
    notebook = work / picture["notebook"]
    course = work / Path(picture["notebook"]).parts[0]
    source = work.parent / "instructor"

    def do(*command, cwd):
        done = subprocess.run([str(c) for c in command], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode:
            raise SystemExit(f"{' '.join(map(str, command))}\n{done.stdout}\n{done.stderr}")

    header = HEADER.format(preset=picture["preset"])
    there = source / notebook.parent.relative_to(course)
    there.mkdir(parents=True)
    # the answers' hashes, from the notebook itself: here, and in no other folder
    run(work.parent / "answers" / notebook.name, [header, *picture["cells"][:-1],
        f"kj.store_solutions({picture['course']!r}, filename={str(there / '.solution_hashes')!r}, copy_to_student=False, "
        f"ext_hash_location={str(work.parent / 'nowhere')!r})"])
    (source / "pyproject.toml").write_text(
        '[project]\nname = "heat-transfer"\nversion = "2027.1"\nrequires-python = ">=3.14"\ndependencies = ["kilojoule"]\n\n'
        f"[tool.uv.sources]\nkilojoule = {{ path = '{ROOT.as_posix()}', editable = true }}\n", encoding="utf-8")
    (source / ".gitignore").write_text(".venv/\nuv.lock\n", encoding="utf-8")
    do("git", "init", "-q", cwd=source)
    do("git", "add", "-A", cwd=source)
    do("git", "-c", "user.name=Instructor", "-c", "user.email=instructor@example.edu", "commit", "-qm", "Homework 3", cwd=source)
    do("git", "clone", "-q", source, course, cwd=work)
    do("uv", "sync", "--inexact", cwd=course)
    do(sys.executable, "-m", "kilojoule", "course", "update", cwd=course)
    run(notebook, [header, *picture["cells"]])
    for step in ("check", "export"):
        do(sys.executable, "-m", "kilojoule", "homework", step, notebook.name, cwd=notebook.parent)


def clear(folder):
    """Delete the folder it worked in, git's read-only files among it, and say so if something holds on to it"""
    def writable(function, path, _):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    for _ in range(10):  # VS Code's other processes take a moment to let go
        try:
            return shutil.rmtree(folder, onexc=writable)
        except OSError:
            time.sleep(1)
    print(f"couldn't delete all of {folder}")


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

    def prepare(name):
        picture = PICTURES[name]
        if "course" in picture:
            hand_out(work, picture)
        else:
            run(work / picture["notebook"], [HEADER.format(preset=picture["preset"]), *picture["cells"]])
        print(f"ran {picture['notebook']}", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(prepare, names))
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
                if "says" in picture:  # a list of VS Code's own, in the window itself
                    for words in picture["says"]:
                        page.locator(".sidebar").get_by_text(words).first.wait_for(timeout=120_000)
                else:
                    frame_of(page, PICTURES[name].get("title", name.capitalize())).evaluate(USE % picture["use"])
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
            code.wait(30)
            clear(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
