// @ts-check
// The Homework view: a student's steps, from getting the course's files to
// making what's turned in (kilojoule/course.py and kilojoule/homework.py)
"use strict";

const { execFile } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const vscode = require("vscode");
const { findPython, venvPython } = require("./backend");
const { StepsView, agreed, commandOf } = require("./steps");
const { NO_SOFTWARE, homework: groups } = require("../media/groups");

/**
 * @typedef {import("./steps").Step} Step
 * @typedef {import("./steps").Group} Group
 * @typedef {{state: import("./steps").State, note: string}} Standing
 */

const UV_GUIDE = "https://docs.astral.sh/uv/getting-started/installation/";

class Homework {
  /** @param {vscode.ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    this.session = session;
    this.kilojoule = session.kilojoule;
    this.target = session.target;
    this.memory = context.workspaceState;
    /** @type {Standing & {key: string} | undefined} */
    this.software = undefined; // what uv said last
    this.view = new StepsView("kilojoule.homework", () => this.read(), session.kilojoule.log);
  }

  /** What to make, if the user has chosen: `""` for what the course takes */
  get format() {
    const chosen = vscode.workspace.getConfiguration("kilojoule").get("homework.format", "course");
    return chosen === "course" ? "" : chosen;
  }

  /** The notebook in use, if it's a file */
  get notebook() {
    const notebook = this.target.notebook?.notebook;
    return notebook?.uri.scheme === "file" && notebook.uri.fsPath.endsWith(".ipynb") ? notebook : undefined;
  }

  /** How things stand: the view's groups @returns {Promise<Group[]>} */
  async read() {
    const { notebook } = this;
    const course = courseFolder(notebook?.uri ?? this.target.uri);
    const uri = notebook?.uri ?? (course ? inside(course) : undefined);
    if (!uri) return [];
    let files, now;
    let trouble = "";
    try {
      if (course && !hasPython(uri)) throw new Error(NO_SOFTWARE);
      await this.kilojoule.use(uri, notebook ? this.target.cells : []);
      if (course) files = await this.kilojoule.ask("course.show", { folder: course });
      if (notebook) {
        const file = notebook.uri.fsPath;
        now = await this.kilojoule.ask("homework.show", { path: file, handwork: this.handwork(file), format: this.format });
      }
    } catch (error) {
      trouble = String(error?.message ?? error);
    }
    const unsaved = !!notebook?.isDirty;
    const listed = [];
    if (course) listed.push(this.courseGroup(course, files, trouble));
    if (notebook) {
      const file = notebook.uri.fsPath;
      listed.push(now
        ? groups.notebookGroup(now, { file, unsaved, handwork: this.handwork(file), format: this.format })
        : groups.troubleGroup(file, trouble, { do: "choose-python" }));
    }
    if (now?.assignment) {
      const made = path.join(now.assignment, "Submission");
      const when = modified(made);
      listed.push(groups.assignmentGroup(now.assignment, now.turn_in, {
        made, when, first: when ? fs.readdirSync(made)[0] ?? "" : "", handwork: this.handwork(now.assignment), format: this.format }));
    }
    return listed.map((group) => ({ ...group, steps: group.steps.map((step) => this.bound(step, notebook)) }));
  }

  /**
   * A step of the list both extensions read, as this one does it
   * @param {any} step @param {vscode.NotebookDocument | undefined} notebook @returns {Step}
   */
  bound(step, notebook) {
    if (step.command || typeof step.act === "function") return step; // this extension's own
    const { run, act, clear } = step;
    if (run) step = { ...step, command: commandOf(run, {
      python: () => findPython(run.save === "notebook" && notebook ? notebook.uri : inside(run.cwd)),
      save: async () => {
        if (run.save !== "notebook") await vscode.workspace.saveAll(false);
        else if (notebook?.isDirty && !(await notebook.save())) throw new Error("The notebook couldn't be saved.");
      },
      after: step.id === "update" ? () => (this.software = undefined) : undefined,
    }) };
    if (act) step = { ...step, act: () => this.act(act) };
    return { ...step, clear: clear ? () => this.act(clear) : undefined };
  }

  /** @param {{do: string, [more: string]: any}} act */
  async act(act) {
    switch (act.do) {
      case "handwork": {
        const picked = await vscode.window.showOpenDialog({
          title: "Your hand work", openLabel: "Use This PDF", filters: { PDF: ["pdf"] }, defaultUri: vscode.Uri.file(act.start),
        });
        if (picked?.length) await this.memory.update(`handwork:${act.what}`, picked[0].fsPath);
        break;
      }
      case "forget-handwork":
        await this.memory.update(`handwork:${act.what}`, undefined);
        break;
      case "reveal":
        await vscode.commands.executeCommand("revealFileInOS", vscode.Uri.file(act.file));
        break;
      case "turn-in": {
        // the student does the uploading, signed in there: nothing is sent from here
        if (act.confirm && !(await agreed(act.confirm.message, act.confirm.yes))) return;
        const files = fs.readdirSync(act.folder);
        await vscode.commands.executeCommand("revealFileInOS", vscode.Uri.file(path.join(act.folder, files[0] ?? "")));
        await vscode.env.openExternal(vscode.Uri.parse(act.url));
        break;
      }
      case "choose-python":
        await vscode.commands.executeCommand("kilojoule.choosePython");
        break;
    }
  }

  // --------------------------------------------------------- course files

  /** @param {string} root @param {any} files @param {string} trouble @returns {Group} */
  courseGroup(root, files, trouble) {
    const uv = findUv();
    /** @type {any[]} */
    const steps = [{
      id: "setup", label: "Set up the software", ...this.softwareState(root, uv),
      tooltip: "Installs what the course uses, kiloJoule among it, in the course folder (`uv sync`). "
        + "Afterward, restart the kernels of notebooks that were running.",
      ...(uv ? {
        command: async () => {
          await this.kilojoule.pause(); // Windows won't replace files a running Python has open
          return { program: uv, args: ["sync", "--inexact"], cwd: root, after: () => this.softwareChanged() };
        },
      } : { act: () => vscode.env.openExternal(vscode.Uri.parse(UV_GUIDE)) }),
    }];
    if (fs.existsSync(path.join(root, ".git"))) steps.push(groups.updateStep(root, files, trouble));
    return groups.courseGroup(root, steps);
  }

  /** What uv says of the course's .venv, asked again when its files change @param {string} root @param {string | undefined} uv @returns {Standing} */
  softwareState(root, uv) {
    if (!uv) return { state: "problem", note: "uv isn't installed: how to get it" };
    if (!fs.existsSync(path.join(root, ".venv"))) return { state: "todo", note: "" };
    const key = [root, ...["pyproject.toml", "uv.lock", ".venv"].map((f) => modified(path.join(root, f)))].join("|");
    if (this.software?.key === key) return { state: this.software.state, note: this.software.note };
    /** @type {Standing & {key: string}} */
    const asked = { key, state: "checking", note: "" };
    this.software = asked;
    execFile(uv, ["sync", "--check", "--inexact"], { cwd: root, timeout: 60000, windowsHide: true }, (error, out, said) => {
      const outdated = !!error && /is outdated/.test(out + said);
      if (error && !outdated) this.kilojoule.log.info(`uv sync --check: ${said || error.message}`); // no network, most likely
      asked.state = outdated ? "stale" : "done";
      asked.note = outdated ? "it has changed" : error ? "couldn't be checked" : "";
      if (this.software === asked) this.view.refresh(true);
    });
    return { state: "checking", note: "" };
  }

  async softwareChanged() {
    this.software = undefined;
    this.kilojoule.resume();
    await this.session.restart();
  }

  // --------------------------------------------------------- hand work

  /** The hand work chosen for a notebook or an assignment, if it's still there @param {string} what */
  handwork(what) {
    const file = this.memory.get(`handwork:${what}`);
    return typeof file === "string" && fs.existsSync(file) ? file : undefined;
  }

  dispose() {
    this.view.dispose();
  }
}

/** @param {string} file */
function modified(file) {
  try {
    return fs.statSync(file).mtimeMs;
  } catch {
    return 0;
  }
}

/** A file in a folder, for what takes a notebook's place @param {string} folder */
function inside(folder) {
  return vscode.Uri.file(path.join(folder, "notebook.ipynb"));
}

/** Whether a notebook in a course folder has a Python of its own to use @param {vscode.Uri} uri */
function hasPython(uri) {
  return !!vscode.workspace.getConfiguration("kilojoule", uri).get("pythonPath", "").trim() || !!venvPython(uri);
}

/**
 * The course folder a file is in: the nearest above it whose pyproject.toml
 * asks for kiloJoule (kiloJoule's own isn't one)
 * @param {vscode.Uri | undefined} uri @returns {string | undefined}
 */
function courseFolder(uri) {
  let folder = uri?.scheme === "file" ? path.dirname(uri.fsPath) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  while (folder) {
    let text = "";
    try {
      text = fs.readFileSync(path.join(folder, "pyproject.toml"), "utf8");
    } catch {
      // none here
    }
    if (/^\s*name\s*=\s*["']kilojoule["']/m.test(text)) return undefined;
    if (/^[^#\n]*["']kilojoule\s*(\[[^\]\n]*\]\s*)?([<>=!~@;][^"'\n]*)?["']/m.test(text)) return folder;
    const above = path.dirname(folder);
    if (above === folder) break;
    folder = above;
  }
  return undefined;
}

/** uv, on the PATH or where its installer puts it (VS Code may have started before that) */
function findUv() {
  const name = process.platform === "win32" ? "uv.exe" : "uv";
  const folders = [...(process.env.PATH ?? "").split(path.delimiter), path.join(os.homedir(), ".local", "bin"), path.join(os.homedir(), ".cargo", "bin")];
  return folders.filter(Boolean).map((f) => path.join(f, name)).find((f) => fs.existsSync(f));
}

module.exports = { Homework, courseFolder };
