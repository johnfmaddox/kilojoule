"""Run the VS Code extension's tests (vscode/test/) in a VS Code of its own

    python tools/test_vscode.py --code PATH/TO/Code.exe

It opens a window for a minute or so, with its own settings and no other
extensions, and closes it. Point ``--code`` at a portable copy (the .zip
from code.visualstudio.com): an installed one won't start a second copy
while an update waits. The Python running this needs kiloJoule installed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = {
    "security.workspace.trust.enabled": False, "workbench.startupEditor": "none", "update.mode": "none",
    "telemetry.telemetryLevel": "off", "files.autoSave": "afterDelay", "window.newWindowDimensions": "default",
    "extensions.ignoreRecommendations": True, "workbench.tips.enabled": False,
}


def run(code, hold=None, port=None, folder=None, settings=None):
    """Run them; True if all pass

    :param hold: a place to stop at, to look at it (``hold()`` in suite.js),
        until a file named ``go`` is in the folder's ``work``
    """
    folder = Path(folder or tempfile.mkdtemp(prefix="kj-vscode-"))
    work = folder / "work"
    user = folder / "user" / "User"
    work.mkdir(parents=True, exist_ok=True)
    user.mkdir(parents=True, exist_ok=True)
    (work / "kilojoule.toml").write_text('[profiles.test]\npreset = "heat transfer"\ntextbook = "bergman7"\n')
    sys.path.insert(0, str(ROOT))
    from kilojoule.solution_hash import store_solution  # the answers a homework test checks

    for name, value in (("Q", 5.0), ("m", 2.0)):
        store_solution(name, value=value, namespace={}, filename=str(work / ".solution_hashes"), sigfigs=3)
    (user / "settings.json").write_text(json.dumps(
        {**SETTINGS, "kilojoule.pythonPath": sys.executable, **(settings or {})}))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VSCODE_", "ELECTRON_"))}
    env.update(KJ_TEST_FOLDER=str(work), PYTHONPATH=str(ROOT), KILOJOULE_CONFIG_DIR=str(folder / "config"), **({"KJ_TEST_HOLD": hold} if hold else {}))
    command = [str(code), str(work), f"--user-data-dir={folder / 'user'}", f"--extensions-dir={folder / 'extensions'}",
               f"--extensionDevelopmentPath={ROOT / 'vscode'}", f"--extensionTestsPath={ROOT / 'vscode' / 'test' / 'suite.js'}",
               "--skip-welcome", "--skip-release-notes", "--disable-gpu", "--no-sandbox", "--disable-updates"]
    if port:
        command.append(f"--remote-debugging-port={port}")
    done = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    results = work / "results.txt"
    print(results.read_text(encoding="utf-8") if results.exists() else done.stdout[-3000:] + done.stderr[-3000:])
    return done.returncode == 0, folder


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--code", type=Path, required=True, help="VS Code's executable")
    parser.add_argument("--only", help="run only the tests whose names match this regular expression")
    args = parser.parse_args()
    if args.only:
        os.environ["KJ_TEST_ONLY"] = args.only
    passed, folder = run(args.code)
    if passed:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        print(f"kept: {folder}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
