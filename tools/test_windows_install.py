"""Try the install page's Windows steps on a clean Windows: MiKTeX, then a notebook's PDF

    python tools/test_windows_install.py [--pypi] [--skip STEP] [--no-start]

It starts Windows Sandbox, a Windows that's empty each time and is thrown
away when its window is closed, so nothing is installed on this computer.
In it, tools/windows_install/check.ps1:

1. installs MiKTeX with the commands on docs/install.md. They're read from
   the page, so what's tried is what the page says
2. installs uv, kiloJoule (built from this checkout) and JupyterLab
3. runs a small notebook with a states table, a plot, a chemical formula
   and a footnote, and exports it with ``export_pdf()`` twice: the first
   time MiKTeX downloads the packages it needs

Each step runs in a PowerShell of its own, as in a new terminal. What it
printed, how long it took, the PDFs, the packages MiKTeX downloaded and its
logs go in ``build/windows-install/results``, in a folder for each run.
``summary.txt`` there says how each step went.

``--skip 3`` leaves out the page's third MiKTeX step, to see what happens to
someone who didn't do it. ``--pypi`` installs the released kiloJoule.

It needs ``uv``, the network, and Windows Sandbox, which Windows Pro,
Enterprise and Education have but don't turn on. To turn it on, in a
PowerShell run as administrator:

    Enable-WindowsOptionalFeature -FeatureName "Containers-DisposableClientVM" -All -Online

The sandbox differs from a student's computer in three ways:

- winget isn't in it, so that's installed first, as Microsoft's page says
- winget asks a new user to agree to its terms. Nobody is there to answer,
  so the command gets the two options that agree
- its user is an administrator
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "install.md"
WORK = ROOT / "build" / "windows-install"
SCRIPTS = ROOT / "tools" / "windows_install"

#: where the sandbox has the two folders it shares with this computer
KIT, RESULTS = r"C:\kit", r"C:\results"
#: winget's options that agree to its terms, which it otherwise asks about
AGREE = " --accept-source-agreements --accept-package-agreements"

NOTEBOOK = (
    "# A notebook's PDF\n\n"
    "Methane burns as $\\ce{CH4 + 2 O2 -> CO2 + 2 H2O}$.[^air]\n\n"
    "[^air]: With the oxygen in air, there's nitrogen on both sides too.",
    ("code", "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('thermo')"),
    "## States",
    ("snippet", "fix_states"),
    ("code", "kj.states.display();"),
    "## The cycle",
    ("snippet", "cycle_diagram"),
)


def miktex_steps(page=None):
    """The commands that install MiKTeX, in order, from the install page"""
    page = PAGE.read_text(encoding="utf-8") if page is None else page
    section = re.search(r"^#### MiKTeX or TeX Live on Windows\n(.*?)(?=^#{1,4} )", page, re.M | re.S)
    if not section:
        raise SystemExit(f"{PAGE}: there's no section on MiKTeX or TeX Live")
    return [command.strip() for command in re.findall(r"```powershell\n(.*?)```", section.group(1), re.S)]


def uv_step(page=None):
    """The command that installs uv on Windows, from the install page's table"""
    page = PAGE.read_text(encoding="utf-8") if page is None else page
    row = re.search(r"^\| Windows \| `(.*astral\.sh/uv.*)` \|$", page, re.M)
    if not row:
        raise SystemExit(f"{PAGE}: there's no command that installs uv on Windows")
    return row.group(1).replace(r"\|", "|")  # a | in a table's cell is written \|


def notebook():
    """The notebook to export, as the JSON to write"""
    from kilojoule import snippets

    def cell(kind, text):
        new = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
        return new | ({"execution_count": None, "outputs": []} if kind == "code" else {})

    cells = []
    for part in NOTEBOOK:
        if isinstance(part, str):
            cells.append(cell("markdown", part))
        elif part[0] == "code":
            cells.append(cell("code", part[1]))
        else:
            cells += [cell("code", snippets.text_of(c)) for c in snippets.get(part[1]).cells({"kj"})]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}}


def sandbox(kit, results):
    """The sandbox's settings, a ``.wsb`` file's text: the two shared folders and what it starts"""
    root = ET.Element("Configuration")
    folders = ET.SubElement(root, "MappedFolders")
    for host, inside, read_only in ((kit, KIT, "true"), (results, RESULTS, "false")):
        folder = ET.SubElement(folders, "MappedFolder")
        ET.SubElement(folder, "HostFolder").text = str(host)
        ET.SubElement(folder, "SandboxFolder").text = inside
        ET.SubElement(folder, "ReadOnly").text = read_only
    ET.SubElement(root, "Networking").text = "Default"
    ET.SubElement(root, "MemoryInMB").text = "8192"
    # through a second PowerShell, or the script would run with no window
    ET.SubElement(ET.SubElement(root, "LogonCommand"), "Command").text = (
        "powershell.exe Start-Process powershell.exe -WindowStyle Maximized -ArgumentList "
        rf"'-ExecutionPolicy Bypass -NoLogo -NoExit -File {KIT}\check.ps1'")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def prepare(pypi=False, skip=()):
    """Write what the sandbox needs in `WORK`; returns the ``.wsb`` file and the results' folder"""
    steps = miktex_steps()
    if wrong := [n for n in skip if not 1 <= n <= len(steps)]:
        raise SystemExit(f"--skip {wrong[0]}: the page's MiKTeX steps are 1 to {len(steps)}")
    kit = WORK / "kit"
    results = WORK / "results" / time.strftime("%Y-%m-%d %H%M%S")
    shutil.rmtree(kit, ignore_errors=True)
    kit.mkdir(parents=True)
    results.mkdir(parents=True)
    package = "kilojoule"
    if not pypi:
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(kit), str(ROOT)], cwd=ROOT, check=True)
        [wheel] = kit.glob("kilojoule-*.whl")
        package = rf"{KIT}\{wheel.name}"
    for script in ("check.ps1", "export.py"):
        shutil.copy(SCRIPTS / script, kit)
    (kit / "sample.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8", newline="\n")
    (kit / "steps.json").write_text(json.dumps({
        "miktex": [{"step": n, "command": command + (AGREE if command.startswith("winget ") else "")}
                   for n, command in enumerate(steps, 1) if n not in skip],
        "skipped": list(skip), "uv": uv_step(), "package": package}, indent=1), encoding="utf-8")
    file = WORK / "install.wsb"
    file.write_text(sandbox(kit, results), encoding="utf-8")
    return file, results


def start(file):
    """Open the sandbox with the settings in `file`"""
    windows = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
    if not (windows / "System32" / "WindowsSandbox.exe").exists() and not shutil.which("wsb"):
        raise SystemExit("Windows Sandbox isn't turned on. In a PowerShell run as administrator:\n\n"
                         '    Enable-WindowsOptionalFeature -FeatureName "Containers-DisposableClientVM" -All -Online\n\n'
                         f"Restart if it asks, then run this again, or open {file}")
    os.startfile(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pypi", action="store_true", help="install the released kiloJoule, not this checkout's")
    parser.add_argument("--skip", type=int, action="append", default=[], metavar="STEP",
                        help="leave out this one of the page's MiKTeX steps (1, 2, ...)")
    parser.add_argument("--no-start", action="store_true", help="write the files, and don't open the sandbox")
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("Windows Sandbox is a part of Windows")
    if not shutil.which("uv"):
        raise SystemExit("test_windows_install needs uv: https://docs.astral.sh/uv/")
    file, results = prepare(args.pypi, args.skip)
    print(f"Settings: {file}\nResults:  {results}")
    if not args.no_start:
        start(file)


if __name__ == "__main__":
    main()
