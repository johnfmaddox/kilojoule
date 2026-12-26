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
const { StepsView, ago, agreed } = require("./steps");

/**
 * @typedef {import("./steps").Step} Step
 * @typedef {import("./steps").Group} Group
 * @typedef {{state: import("./steps").State, note: string}} Standing
 */

const UV_GUIDE = "https://docs.astral.sh/uv/getting-started/installation/";
const NO_SOFTWARE = "Set up the software first";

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
    const groups = [];
    if (course) groups.push(this.courseGroup(course, files, trouble));
    if (notebook) groups.push(now ? this.notebookGroup(notebook, now) : this.troubleGroup(notebook, trouble));
    if (now?.assignment) groups.push(this.assignmentGroup(now.assignment, now.turn_in));
    return groups;
  }

  // --------------------------------------------------------- course files

  /** @param {string} root @param {any} files @param {string} trouble @returns {Group} */
  courseGroup(root, files, trouble) {
    const uv = findUv();
    /** @type {Step[]} */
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
    if (fs.existsSync(path.join(root, ".git"))) {
      const when = files?.fetched ? files.fetched * 1000 : 0;
      steps.push({
        id: "update", label: "Get the latest files", always: true,
        state: files?.behind ? "stale" : Date.now() - when < 20 * 3600e3 ? "done" : "todo",
        note: trouble === NO_SOFTWARE ? "after the software" : files?.behind ? "there are new files" : when ? ago(when) : "",
        tooltip: "Brings in what your instructor has added or changed. Your work stays: a file you both changed is kept "
          + "beside the new one, as `name (mine)`.",
        command: async () => {
          if (files?.ahead && !(await agreed(
            `You've made ${files.ahead === 1 ? "a commit" : `${files.ahead} commits`} in ${path.basename(root)}. Getting the latest `
            + "files turns that back into changes in your files; nothing in them is lost.", "Get the Latest Files"))) return undefined;
          await vscode.workspace.saveAll(false);
          return {
            program: await findPython(inside(root)), args: ["-P", "-m", "kilojoule.course", "update"], cwd: root,
            after: () => (this.software = undefined),
          };
        },
      });
    }
    return { id: "course", label: "Course files", note: path.basename(root), tooltip: root, steps };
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

  // --------------------------------------------------------- a notebook

  /** @param {vscode.NotebookDocument} notebook @param {string} trouble @returns {Group} */
  troubleGroup(notebook, trouble) {
    const file = notebook.uri.fsPath;
    /** @type {Step} */
    const step = trouble === NO_SOFTWARE
      ? { id: "trouble", label: trouble, icon: "arrow-up", act: () => {} }
      : { id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: trouble, tooltip: trouble,
        act: () => vscode.commands.executeCommand("kilojoule.choosePython") };
    return { id: `notebook:${file}`, label: path.basename(file, ".ipynb"), tooltip: file, steps: [step] };
  }

  /** @param {vscode.NotebookDocument} notebook @param {any} now what kiloJoule says of it @returns {Group} */
  notebookGroup(notebook, now) {
    const file = notebook.uri.fsPath;
    const made = now.export;
    /** @param {string} command @param {() => string[]} more */
    const run = (command, more = () => []) => async () => {
      if (notebook.isDirty && !(await notebook.save())) throw new Error("The notebook couldn't be saved.");
      return {
        program: await findPython(notebook.uri), cwd: path.dirname(file),
        args: ["-P", "-m", "kilojoule.homework", command, path.basename(file), ...more()],
      };
    };
    /** @type {Step[]} */
    const steps = [
      {
        id: "check", label: "Check my answers", ...checkState(now.check, notebook.isDirty),
        tooltip: "Runs a copy of the notebook from the top, as **Restart and Run All** does, and says which cells stop and "
          + "which answers are right. Your notebook is saved first, and isn't changed.",
        command: run("check"),
      },
      this.handworkStep("handwork", file),
      {
        id: "export", label: "Make the files to turn in", covers: ["check"], ...exportState(made, notebook.isDirty),
        ...(now.trouble ? { note: "a PDF needs LaTeX, which isn't here" } : {}),
        tooltip: "Checks the notebook the same way, then puts it, and "
          + ({ html: "a page", pdf: "a PDF", both: "a page and a PDF" }[now.format] ?? "a copy")
          + " anyone can open, in a `Submission` folder beside it." + (now.trouble ? `\n\n${now.trouble}` : ""),
        command: run("export", () => this.exportArguments(file)),
      },
    ];
    if (made?.files?.length) steps.push(openStep("open", path.join(made.folder, made.files[made.files.length - 1])));
    // an assignment's notebooks are turned in together
    if (made?.files?.length && now.turn_in && !now.assignment) {
      steps.push(turnInStep("turn-in", made.folder, now.turn_in, made.current && !notebook.isDirty));
    }
    return { id: `notebook:${file}`, label: path.basename(file, ".ipynb"), note: now.started ? "" : "not started", tooltip: file, steps };
  }

  /** @param {string} folder @param {any} page where it's turned in @returns {Group} */
  assignmentGroup(folder, page) {
    const made = path.join(folder, "Submission");
    const when = modified(made);
    /** @type {Step[]} */
    const steps = [
      this.handworkStep("handwork-all", folder),
      {
        id: "export-all", label: "Make the files for every problem", state: "todo", note: when ? ago(when) : "",
        tooltip: "Checks each problem's notebook you've started, and puts what to turn in for all of them in one `Submission` folder.",
        command: async () => {
          await vscode.workspace.saveAll(false);
          return {
            program: await findPython(inside(folder)), cwd: folder,
            args: ["-P", "-m", "kilojoule.homework", "export", folder, ...this.exportArguments(folder)],
          };
        },
      },
    ];
    if (when) steps.push(openStep("open-all", path.join(made, fs.readdirSync(made)[0] ?? "")));
    if (when && page) steps.push(turnInStep("turn-in-all", made, page, true));
    return { id: `assignment:${folder}`, label: "The whole assignment", note: path.basename(folder), tooltip: folder, steps };
  }

  // --------------------------------------------------------- hand work

  /** The hand work chosen for a notebook or an assignment, if it's still there @param {string} what */
  handwork(what) {
    const file = this.memory.get(`handwork:${what}`);
    return typeof file === "string" && fs.existsSync(file) ? file : undefined;
  }

  /** @param {string} id @param {string} what @returns {Step} */
  handworkStep(id, what) {
    const chosen = this.handwork(what);
    /** @param {string | undefined} file */
    const keep = (file) => this.memory.update(`handwork:${what}`, file);
    return {
      id, label: chosen ? "Hand work" : "Add hand work…", icon: "file-pdf", input: true, note: chosen ? path.basename(chosen) : "if you have any",
      tooltip: "A PDF of the worksheet with your hand work on it, written on a tablet or scanned. Each part's pages go with that part.",
      act: async () => {
        const picked = await vscode.window.showOpenDialog({
          title: "Your hand work", openLabel: "Use This PDF", filters: { PDF: ["pdf"] },
          defaultUri: vscode.Uri.file(chosen ? path.dirname(chosen) : id === "handwork" ? path.dirname(what) : what),
        });
        if (picked?.length) await keep(picked[0].fsPath);
      },
      clear: chosen ? () => keep(undefined) : undefined,
    };
  }

  /** @param {string} what */
  exportArguments(what) {
    const handwork = this.handwork(what);
    return [...(this.format ? ["--format", this.format] : []), ...(handwork ? ["--handwork", handwork] : [])];
  }

  dispose() {
    this.view.dispose();
  }
}

/** @param {any} check @param {boolean} unsaved @returns {Standing} */
function checkState(check, unsaved) {
  if (!check) return { state: "todo", note: "" };
  const found = [
    check.errors ? `${check.errors} ${check.errors === 1 ? "cell" : "cells"} stopped` : "",
    check.answers ? `${check.right} of ${check.answers} right` : check.errors ? "" : "runs from the top",
  ].filter(Boolean).join(", ");
  if (!check.current || unsaved) return { state: "stale", note: `changed since: ${found}` };
  return { state: check.errors || check.right < check.answers ? "look" : "done", note: found };
}

/** @param {any} made @param {boolean} unsaved @returns {Standing} */
function exportState(made, unsaved) {
  if (!made) return { state: "todo", note: "" };
  const when = ago(Date.parse(made.when));
  return made.current && !unsaved ? { state: "done", note: when } : { state: "stale", note: `something changed since ${when}` };
}

/** @param {string} id @param {string} file @returns {Step} */
function openStep(id, file) {
  return {
    id, label: "Show the files", icon: "folder-opened", tooltip: `Opens the folder to upload them from: \`${path.dirname(file)}\``,
    act: () => vscode.commands.executeCommand("revealFileInOS", vscode.Uri.file(file)),
  };
}

/**
 * Opens the page to upload the files to, and their folder. The student does
 * the uploading, signed in there: nothing is sent from here.
 * @param {string} id @param {string} folder @param {{url: string, own: boolean}} page
 * @param {boolean} current whether the files are of the notebook as it is @returns {Step}
 */
function turnInStep(id, folder, page, current) {
  const site = vscode.Uri.parse(page.url).authority;
  return {
    id, label: "Turn them in…", icon: "cloud-upload", note: page.own ? site : `${site}: find the assignment there`,
    tooltip: `Opens \`${page.url}\`, and the folder with the files to upload to it.`,
    act: async () => {
      if (!current && !(await agreed("The notebook has changed since these files were made. Make them again to turn in what's in it now.",
        "Turn In the Old Files"))) return;
      const files = fs.readdirSync(folder);
      await vscode.commands.executeCommand("revealFileInOS", vscode.Uri.file(path.join(folder, files[0] ?? "")));
      await vscode.env.openExternal(vscode.Uri.parse(page.url));
    },
  };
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
