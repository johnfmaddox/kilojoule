"""Try kiloJoule's JupyterLab extension (jupyterlab/) in a JupyterLab server, and say what went wrong

    python tools/test_lab.py --jupyter PATH/TO/jupyter [--app lab] [--app notebooks] [--only TEXT] [--keep FOLDER]

It starts a server in a folder of its own, with this checkout's extension
and this checkout's kiloJoule in the kernels, and tries, with the keys and
clicks of a person:

- ``views``: the Formulas, Snippets, Figures and Properties views and the Tab
  stops of what they insert, as tools/test_lite.py does in the browser's
  Python, and a fluid's state looked up;
- ``homework``: the Homework view checks a notebook, sees it change, makes
  the files to turn in, and takes hand work;
- ``settings``: the Settings view lists the notebook's settings and its
  settings files, opens one at a line, and makes a new one;
- ``footnotes``: a Markdown cell's footnotes are drawn, with a note in
  another cell, and drawn again when that note or the marks' kind changes.

``--jupyter`` is the ``jupyter`` of a Python with JupyterLab 4 (and
Jupyter Notebook 7, for ``--app notebooks``), ipykernel, nbconvert and what
kiloJoule needs; kiloJoule itself needn't be installed there. The Python
running this needs Playwright with a browser, as tools/test_lite.py does.
A step that runs a notebook takes a minute.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_lite  # noqa: E402  (the views' and the Tab stops' checks)

FOLDER = "share/jupyter/labextensions/"
SETUP = "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup(profile='test')"

def notebook(cells):
    """A notebook's JSON, of code cells given as text and others as they are"""
    return json.dumps({"nbformat": 4, "nbformat_minor": 5,
                       "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                    "language_info": {"name": "python"}},
                       "cells": [cell if isinstance(cell, dict) else
                                 {"cell_type": "code", "id": f"c{i}", "metadata": {}, "execution_count": None, "outputs": [],
                                  "source": cell} for i, cell in enumerate(cells)]})


#: the footnotes' notebook: two notes, one of them in the last cell, which a calculation's saved output refers to also
NOTED = [
    {"cell_type": "markdown", "id": "a", "metadata": {},
     "source": "The wall is thin.[^bi] Its loss is small.[^loss]\n\n[^loss]: Below **2 %**."},
    "import kilojoule as kj\nkj.setup('thermo', display={'note_marks': 'letters'})",
    {"cell_type": "code", "id": "b", "metadata": {}, "execution_count": 1, "source": "%%kilojoule\n'Checked.[^bi]'",
     "outputs": [{"output_type": "display_data", "metadata": {},
                  "data": {"text/markdown": "Checked.[^bi]\n\n", "text/plain": "<IPython.core.display.Markdown object>"}}]},
    {"cell_type": "markdown", "id": "c", "metadata": {}, "source": "[^bi]: Its Biot number, $Bi = hL/k$, is below 0.1."},
]


def extension(folder):
    """The extension's files as the wheel lays them out, in `folder`: what pyproject.toml lists"""
    listed = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["data-files"]
    for where, files in listed.items():
        made = folder / where.removeprefix(FOLDER)
        made.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copy(ROOT / file, made / Path(file).name)
    return folder


def files(work):
    """What the server shows: a notebook for the views, and a homework folder with its answers and settings"""
    sys.path.insert(0, str(ROOT))
    from kilojoule.solution_hash import store_solution

    homework = work / "course" / "hw"
    homework.mkdir(parents=True)
    (work / "try.ipynb").write_text(notebook(["import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('heat transfer')", ""]),
                                    encoding="utf-8")
    (work / "notes.ipynb").write_text(notebook(NOTED), encoding="utf-8")
    (homework / "hw.ipynb").write_text(notebook([SETUP, "Q = 5.0\nm = 3.0"]), encoding="utf-8")
    (homework / "kilojoule.toml").write_text('# the course\'s\n\n[profiles.test]\npreset = "heat transfer"\ntextbook = "bergman7"\n',
                                             encoding="utf-8")
    (homework / "pages.pdf").write_bytes(b"%PDF")
    for name, value in (("Q", 5.0), ("m", 2.0)):
        store_solution(name, value=value, namespace={}, filename=str(homework / ".solution_hashes"), sigfigs=3)
    return homework


def serve(jupyter, folder):
    """Start a JupyterLab server for `folder`'s ``work``; the process and its address"""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("JUPYTER")}
    env.update(JUPYTER_CONFIG_DIR=str(folder / "jupyter" / "config"), JUPYTER_DATA_DIR=str(folder / "jupyter" / "data"),
               JUPYTER_RUNTIME_DIR=str(folder / "jupyter" / "runtime"), KILOJOULE_CONFIG_DIR=str(folder / "config"),
               PYTHONPATH=str(ROOT))  # the kernels', and what they start
    # no question about Jupyter's news over the side bar
    asked = folder / "jupyter" / "config" / "lab" / "user-settings" / "@jupyterlab" / "apputils-extension"
    asked.mkdir(parents=True)
    (asked / "notification.jupyterlab-settings").write_text('{"fetchNews": "false"}', encoding="utf-8")
    log = open(folder / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen(
        [str(jupyter), "lab", "--no-browser", f"--port={port}", "--ServerApp.port_retries=0", "--IdentityProvider.token=",
         "--ServerApp.password=", f"--ServerApp.root_dir={folder / 'work'}",
         f"--LabApp.extra_labextensions_path={extension(folder / 'labextensions')}"],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    address = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            urllib.request.urlopen(f"{address}/api/status")
            return server, address
        except OSError:
            if server.poll() is not None:
                break
            time.sleep(0.5)
    stop(server)
    raise SystemExit(f"The server didn't start: see {folder / 'server.log'}")


def stop(server):
    """Stop a server :func:`serve` started, and its kernels"""
    if sys.platform == "win32":
        # there `jupyter lab` starts the server as a process of its own, which goes on without it, as do the kernels
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True)
    else:
        server.terminate()  # the server itself, which stops its kernels
    try:
        server.wait(20)
    except subprocess.TimeoutExpired:
        server.kill()


def remove(folder):
    """Remove the folder of a server that's been stopped"""
    for _ in range(20):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            break
        time.sleep(0.5)  # on Windows a file can't be removed until the last process that had it open is gone


class Looking:
    """A view of steps on a page, to click in and to read"""

    def __init__(self, page, view):
        self.page = page
        self.view = view
        self.found = []
        page.evaluate(test_lite.SEE)

    def see(self):
        return self.page.evaluate(f"window.kjSee('{self.view}')")

    def step(self, id):
        """A step's state and note, or None"""
        return next(([state, note] for _, _, steps in self.see()["groups"] for name, state, _, note in steps if name == id), None)

    def click(self, id):
        self.page.click(f'#kilojoule-{self.view} [data-step="{id}"] button.kj-step')

    def until(self, what, test, seconds=60):
        """Wait for `test` of what's seen; a line in `found` if it never is"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            seen = self.see()
            try:
                if test(seen):
                    return True
            except (LookupError, TypeError):
                pass
            self.page.wait_for_timeout(200)
        self.found.append(f"waited {seconds} s for {what}: {json.dumps(self.see())[:700]}")
        return False

    def check(self, what, test):
        if not test:
            self.found.append(f"{what}: {json.dumps(self.see())[:700]}")


def homework_problems(page, homework, lab):
    """Try the Homework view on the notebook open in `page`; what's wrong, as lines of text"""
    look = Looking(page, "homework")
    made = homework / "Submission"
    page.evaluate("window.kjLab.session.app.commands.execute('kilojoule:homework')")
    if not look.until("the notebook's steps", lambda seen: seen["groups"][0][2][0][0] == "check", 240):
        return look.found
    look.check("the steps aren't the ones to start with", look.see()["groups"] == [["hw", "", [
        ["check", "todo", "Check my answers", ""], ["handwork", "act", "Add hand work…", "if you have any"],
        ["export", "todo", "Make the files to turn in", ""]]]])

    look.click("check")
    look.until("the check to start", lambda seen: look.step("check")[0] == "running", 30)
    look.until("the check to finish", lambda seen: look.step("check")[0] not in ("running", "todo"), 300)
    seen = look.see()
    look.check("the check didn't find one answer of two right", look.step("check") == ["look", "1 of 2 right"])
    look.check("what the check wrote isn't shown", "1 of 2" in seen["log"] and seen["heading"] == "Check my answers: finished")
    look.check("a check made files to turn in", not made.exists())

    # the answer put right, not saved yet: the check is of what was
    page.evaluate("""() => {
      const notebook = window.kjLab.session.app.shell.currentWidget.content;
      notebook.widgets[1].model.sharedModel.setSource("Q = 5.0\\nm = 2.0");
    }""")
    look.until("the change to be seen", lambda seen: look.step("check") == ["stale", "changed since: 1 of 2 right"], 30)
    page.click('#kilojoule-homework [data-group^="notebook:"] header button')  # Run all
    look.until("the files to be made", lambda seen: look.step("export")[0] == "done", 300)
    look.check("after Run all, the check isn't of the notebook as saved", look.step("check") == ["done", "2 of 2 right"])
    look.check("the files to turn in aren't there", made.is_dir() and sorted(f.name for f in made.iterdir()) == ["hw.html", "hw.ipynb"])
    look.check("there's no step to show the files", look.step("open") is not None)
    # all done: nothing runs again
    when = (made / "hw.html").stat().st_mtime if made.is_dir() else 0
    page.click('#kilojoule-homework [data-group^="notebook:"] header button')
    look.until("Run all to say there's nothing to do", lambda seen: "everything's done" in seen["said"], 30)
    look.check("Run all made the files again", made.is_dir() and (made / "hw.html").stat().st_mtime == when)

    # hand work: chosen in JupyterLab's own dialog, it goes in the command line; this one can't be read
    look.click("handwork")
    try:
        page.click('.jp-Dialog .jp-DirListing-item:has-text("pages.pdf")', timeout=30_000)
        page.click(".jp-Dialog button.jp-mod-accept")
    except Exception as error:
        look.found.append(f"the dialog to choose hand work: {str(error).splitlines()[0]}")
        return look.found
    look.until("the hand work to be listed", lambda seen: look.step("handwork") == ["act", "pages.pdf"], 30)
    look.check("hand work didn't put the files out of date", look.step("export")[0] == "stale")
    look.click("export")
    look.until("the files with hand work to be tried", lambda seen: look.step("export")[0] == "problem", 300)
    look.check("a PDF that can't be read isn't said", look.step("export") == ["problem", "didn't finish: see below"])
    page.click('#kilojoule-homework [data-step="handwork"] button.kj-clear')
    look.until("the hand work to be taken out", lambda seen: look.step("handwork") == ["act", "if you have any"], 30)
    look.check("without the hand work the files aren't good again", look.step("export")[0] == "done")
    if lab:
        look.click("open")
        look.check("showing the files said something", look.see()["said"] == "")
        try:
            page.wait_for_function("/Submission\\W*$/.test(document.querySelector('.jp-FileBrowser .jp-BreadCrumbs')?.textContent ?? '')",
                                   timeout=30_000)
        except Exception:
            look.found.append("the file browser didn't go to the folder of files to turn in: "
                              + page.evaluate("document.querySelector('.jp-FileBrowser .jp-BreadCrumbs')?.textContent ?? 'no file browser'"))
    else:  # Jupyter Notebook has no file browser beside a notebook: the folder, in a tab of the browser's
        with page.context.expect_page(timeout=30_000) as opened:
            look.click("open")
        look.check("the folder of files to turn in didn't open", opened.value.url.endswith("/tree/course/hw/Submission"))
    return look.found


def pick_problems(page, look):
    """Pick a setting's value from its list: it's written in the setup() line, and applies once that cell runs"""
    source = "window.kjLab.session.panel.content.widgets[0].model.sharedModel.getSource()"
    row = "option:display.uncertainty"

    def pick(label):
        look.click(row)
        page.select_option(".jp-Dialog select", label=label, timeout=30_000)
        page.click(".jp-Dialog button.jp-mod-accept")

    look.check("uncertainty isn't shown as it stands", look.step(row) == ["act", "nowhere"])
    pick("On results")
    look.until("the pick to be listed", lambda seen: look.step(row) == ["stale", "on results, once setup() runs again"], 60)
    look.check("the setup() line doesn't have the pick", page.evaluate(source).endswith(
        "kj.setup(profile='test', display={\"uncertainty\": \"result\"})"))
    page.click("#kilojoule-settings .kj-said button")  # Run the cell
    look.until("the pick to apply", lambda seen: look.step(row) == ["act", "on results · setup()"], 240)
    pick("Take it out of setup(): What the profile, your own settings or kiloJoule gives applies again")
    page.wait_for_function(f"{source}.endsWith(\"kj.setup(profile='test')\")", timeout=30_000)
    page.click("#kilojoule-settings .kj-said button")
    look.until("it to be as it was", lambda seen: look.step(row) == ["act", "nowhere"], 120)


def settings_problems(page, folder, lab):
    """Try the Settings view on the notebook open in `page`; what's wrong, as lines of text"""
    look = Looking(page, "settings")
    page.evaluate("window.kjLab.session.app.commands.execute('kilojoule:settings')")
    if not look.until("the notebook's settings", lambda seen: seen["groups"][0][0] == "This notebook", 240):
        return look.found
    # (the notebook's setup() has run in its kernel, or not: the files and its line are listed either way)
    groups = look.see()["groups"]
    look.check("the notebook's profile isn't shown with its file",
               groups[0][1] == "hw" and groups[0][2][0] == ["profile", "act", "Profile test", "from hw/kilojoule.toml"])
    look.check("the settings to pick from aren't listed",
               [g[0] for g in groups[1:4]] == ["What calculations show", "Solver and optimizer", "Uncertainty"])
    look.check("the settings file isn't listed with its profile",
               groups[4][:2] == ["hw/kilojoule.toml", ""] and groups[4][2][0][2] == "Profile test")
    look.check("making your own isn't offered", groups[-1][0] == "No file yet" and [s[2] for s in groups[-1][2]] == ["Make my own…"])
    pick_problems(page, look)
    own = folder / "config" / "kilojoule.toml"
    look.click("new-own")
    look.until("your own settings file to be listed", lambda seen: "My own settings" in [g[0] for g in seen["groups"]], 30)
    look.check("your own file wasn't made, or it isn't said where",
               own.is_file() and "outside the folder JupyterLab shows" in look.see()["said"])
    if lab:  # (Jupyter Notebook opens a file in a tab of the browser's)
        look.click("profile")
        try:
            page.wait_for_function("""() => {
              const shown = window.kjLab.session.app.shell.currentWidget;
              return shown?.context?.path === "course/hw/kilojoule.toml" && shown.content.editor.getCursorPosition().line === 2;
            }""", timeout=30_000)
        except Exception:
            look.found.append("the settings file didn't open at its profile's line")
        # written wrong and saved: the view says which line
        page.evaluate("""async () => {
          const shown = window.kjLab.session.app.shell.currentWidget;
          await shown.context.ready;
          shown.content.model.sharedModel.setSource('[profiles.test]\\npreset = "heat transfer"\\nunit = "kSI"\\n');
          await shown.context.save();
        }""")
        look.until("what's wrong with the file", lambda seen: seen["groups"][4][1] == "1 to look at" and seen["groups"][4][2][0][2] == "Line 3", 30)
        look.click("profile")  # its profile is on another line now
        try:
            page.wait_for_function("window.kjLab.session.app.shell.currentWidget.content.editor.getCursorPosition().line === 0", timeout=30_000)
        except Exception:
            look.found.append("the settings file's cursor didn't go to the profile's new line")
    return look.found


def footnote_problems(page):
    """Try the footnotes of the notebook open in `page` (:data:`NOTED`); what's wrong, as lines of text"""
    found = []

    def until(what, wanted, seconds=60):
        """Wait for each cell's text to be as `wanted` (math as ~); an empty one isn't looked at"""
        seen = []
        for _ in range(seconds * 4):
            seen = page.evaluate("""() => (window.kjLab.session.tracker.currentWidget?.content.widgets ?? []).map((cell) => {
              const shown = cell.node.querySelector(cell.model.type === "markdown" ? ".jp-MarkdownOutput" : ".jp-OutputArea-output");
              if (!shown) return "";
              const copy = shown.cloneNode(true);
              copy.querySelectorAll("mjx-container").forEach((math) => math.replaceWith("~"));
              copy.querySelectorAll(".jp-InternalAnchorLink").forEach((link) => link.remove());
              return copy.textContent.replace(/\\s+/g, " ").trim();
            })""")
            if len(seen) == len(wanted) and all(not want or want == text for want, text in zip(wanted, seen)):
                return
            if any("Traceback" in text for text in seen):
                break
            page.wait_for_timeout(250)
        found.append(f"{what}: {seen}")

    note = "Its Biot number, ~, is below 0.1."
    until("a note in another cell isn't drawn", [
        f"The wall is thin.† Its loss is small.‡ † {note} ‡ Below 2 %.", "", f"Checked.† † {note}", f"[^bi]: {note}"], 120)
    if page.evaluate("document.querySelectorAll('.jp-MarkdownOutput small strong').length") != 1:
        found.append("a note's Markdown isn't drawn")
    page.evaluate("""() => window.kjLab.session.tracker.currentWidget.content.widgets[3].model.sharedModel.setSource("[^bi]: Changed.")""")
    until("a changed note isn't drawn where its marks are", [
        "The wall is thin.† Its loss is small.‡ † Changed. ‡ Below 2 %.", "", "Checked.† † Changed.", "[^bi]: Changed."])
    page.evaluate("""async () => {
      const { app, tracker } = window.kjLab.session;
      tracker.currentWidget.content.activeCellIndex = 1;
      await app.commands.execute("notebook:run-cell");
    }""")
    until("the marks aren't the kind that setup() asks for", [
        "The wall is thin.a Its loss is small.b a Changed. b Below 2 %.", "", "Checked.a a Changed.", "[^bi]: Changed."], 180)
    return found


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jupyter", type=Path, required=True, help="the jupyter of a Python with JupyterLab")
    parser.add_argument("--app", action="append", choices=("lab", "notebooks"), help="the interface to try (default: lab)")
    parser.add_argument("--only", default="", help="views, homework, settings or footnotes")
    parser.add_argument("--browser", default="chromium")
    parser.add_argument("--keep", type=Path, help="a folder for a picture of each, and the server's files")
    args = parser.parse_args()
    failed = 0
    with sync_playwright() as playwright:
        browser = getattr(playwright, args.browser).launch()
        for app in args.app or ["lab"]:
            where = "JupyterLab" if app == "lab" else "Jupyter Notebook"
            folder = Path(tempfile.mkdtemp(prefix="kj-lab-"))
            homework = files(folder / "work")
            server, address = serve(args.jupyter, folder)
            tries = {
                "views": ("try.ipynb", lambda page: test_lite.view_problems(page.evaluate(test_lite.VIEWS)) + test_lite.stop_problems(page)
                          + test_lite.property_problems(page, fluid=True) + test_lite.plot_problems(page, fluid=True)),
                "homework": ("course/hw/hw.ipynb", lambda page: homework_problems(page, homework, app == "lab")),
                "settings": ("course/hw/hw.ipynb", lambda page: settings_problems(page, folder, app == "lab")),
                "footnotes": ("notes.ipynb", footnote_problems),
            }
            try:
                for name, (file, problems) in tries.items():
                    if args.only not in name:
                        continue
                    page = browser.new_context(viewport={"width": 1500, "height": 1000}).new_page()
                    page.set_default_timeout(300_000)
                    start = time.monotonic()
                    # (in JupyterLab, a workspace of its own: the last one's tabs and side bar aren't brought back)
                    page.goto(f"{address}/{f'lab/workspaces/{name}/tree' if app == 'lab' else 'notebooks'}/{file}")
                    try:
                        page.wait_for_function("window.kjLab !== undefined", timeout=120_000)
                        found = problems(page)
                    except Exception as error:  # what it waited for and didn't see
                        found = [str(error).splitlines()[0]]
                    failed += bool(found)
                    print(f"{'FAILED' if found else 'ok':7}{name} in {where} ({time.monotonic() - start:.0f} s)", flush=True)
                    for line in found:
                        print("       " + line)
                    if args.keep:
                        args.keep.mkdir(parents=True, exist_ok=True)
                        page.screenshot(path=args.keep / f"{name} in {app}.png")
                    page.context.close()
            finally:
                stop(server)
            if args.keep:
                shutil.copytree(folder, args.keep / f"server for {app}", dirs_exist_ok=True)
            remove(folder)
        browser.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
