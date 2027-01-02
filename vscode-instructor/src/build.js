// @ts-check
// The Build view: what's made from the notebook in use, and from the
// assignments it's in (kilojoule/assignments/)
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { openFile, openStep, standing, toCheck } = require("./show");

const BUILD = ["-P", "-m", "kilojoule", "assignments", "build"];
const GUIDE = "https://github.com/johnfmaddox/kilojoule/blob/devel/docs/assignments.md#problem-folders";

class Build {
  /** @param {any} kit */
  constructor(kit) {
    this.kit = kit;
    /** @type {() => any} */
    this.done = () => {}; // told when something was built
    this.view = new kit.StepsView("kilojoule-instructor.build", () => this.read(), kit.log);
    this.watching = [
      this.view,
      vscode.commands.registerCommand("kilojoule-instructor.build.open", () => vscode.commands.executeCommand("kilojoule-instructor.build.focus")),
    ];
  }

  /** How things stand: the view's groups */
  async read() {
    const { file } = this.kit.subject;
    if (!file || !fs.existsSync(file)) return [];
    let now;
    try {
      await this.kit.kilojoule.start(vscode.Uri.file(file));
      now = await this.kit.kilojoule.ask("build.show", { path: file });
    } catch (error) {
      const why = String(error?.message ?? error);
      return [{ id: "trouble", label: path.basename(file), steps: [{ id: "trouble", label: "kiloJoule isn't ready", state: "problem",
        note: why, tooltip: why, act: () => vscode.commands.executeCommand("kilojoule.choosePython") }] }];
    }
    const groups = [];
    if (now.problem) groups.push(this.problemGroup(now.problem, now.varied));
    else if (file.endsWith(".ipynb") && (now.folder || !now.assignments.length)) groups.push(this.plainGroup(file, now.folder));
    for (const assignment of now.assignments) groups.push(this.assignmentGroup(assignment));
    return groups;
  }

  /** A command line that builds a problem's folder or an assignment file @param {string} what @param {string[]} [more] */
  command(what, more = []) {
    return async () => {
      await this.save(what);
      return {
        program: await this.kit.findPython(vscode.Uri.file(what)), cwd: path.dirname(what),
        args: [...BUILD, path.basename(what), ...more], after: () => this.done(),
      };
    };
  }

  /** Save what's open there: a build reads the files @param {string} what */
  async save(what) {
    const folder = fs.statSync(what).isDirectory() ? what : path.dirname(what);
    const inside = (/** @type {vscode.Uri} */ uri) => uri.scheme === "file" && !/^\.\.|^[a-z]:/i.test(path.relative(folder, uri.fsPath));
    for (const document of [...vscode.workspace.notebookDocuments, ...vscode.workspace.textDocuments])
      if (document.isDirty && inside(document.uri) && !(await document.save()))
        throw new Error(`${path.basename(document.uri.fsPath)} couldn't be saved.`);
  }

  /** A build's state, with changes not saved yet counted @param {any} status */
  standing(status) {
    const { source } = status.files;
    if (source && status.state === "built" && this.kit.subject.open(source)?.isDirty) return { state: "stale", note: "it has changes to save" };
    return standing(status, this.kit.ago);
  }

  /** @param {any} status @param {boolean} varied */
  problemGroup(status, varied) {
    const { path: folder, files } = status;
    /** @type {any[]} */
    const steps = [
      {
        id: `build:${folder}`, label: "Build it", ...this.standing(status),
        tooltip: "Makes the student version, the worksheet, the solution with its PDF and page, the rubric and the answers, from the "
          + "notebook with the outputs it has. The notebook is saved first.\n\nIf its `problem.toml` says only `kind = [\"exam\"]`, "
          + "students get no answer checks.",
        command: this.command(folder),
      },
      ...toCheck(`build:${folder}`, status.state === "built" ? status.warnings : [], () => openFile(files.source)),
      {
        id: `run:${folder}`, label: "Run it from the top, then build", icon: "run-all",
        tooltip: "Runs the notebook in a fresh kernel and saves it with its new outputs, then builds it.",
        command: this.command(folder, ["--execute"]),
      },
      ...status.versions.map((v) => ({
        id: `version:${folder}:${v.version}`, label: `Version ${v.version}`, ...standing(v, this.kit.ago),
        tooltip: ["Draws its values again, and builds it.", "", ...v.warnings.map((w) => `- ${w}`)].join("\n"),
        command: this.command(folder, ["--version", v.version]),
      })),
    ];
    if (varied) steps.push(this.newVersion(status));
    steps.push(openStep(`open:${folder}`, files, folder));
    return { id: `problem:${folder}`, label: status.name, note: "this problem", tooltip: folder, steps };
  }

  /** A notebook that isn't a problem folder's yet @param {string} file @param {string | null} folder the one it would make */
  plainGroup(file, folder) {
    /** @type {any[]} */
    const steps = [{
      id: "layout", label: folder ? "What a problem folder is" : "Not in a problem folder", icon: "info", note: folder ? "" : "what that is",
      tooltip: "A problem folder has one source notebook at its top. Building writes `Student`, `Solution` and `Instructor` folders beside it.",
      act: () => vscode.env.openExternal(vscode.Uri.parse(GUIDE)) }];
    if (folder)
      steps.unshift({
        id: `first:${folder}`, label: "Run it, and build it as a problem", icon: "add",
        note: "in its own folder", tooltip: "Runs the notebook from the top, then makes `Student`, `Solution` and `Instructor` folders beside it.",
        command: this.command(folder, ["--execute"]) });
    return { id: `plain:${file}`, label: path.basename(file, ".ipynb"), tooltip: file, steps };
  }

  /** @param {any} status */
  newVersion(status) {
    return {
      id: `new:${status.path}`, label: "Make another version…", icon: "add",
      tooltip: "Draws new values for its varied givens, and builds that version in `Versions`.",
      command: async () => {
        const used = status.versions.map((v) => v.version);
        const letter = await vscode.window.showInputBox({
          title: `Another version of ${status.name}`, prompt: "Its letter",
          value: [..."BCDEFGHIJKLMNOPQRSTUVWXYZ"].find((l) => !used.includes(l)) ?? "",
          validateInput: (text) => /^[B-Z]$/i.test(text.trim()) ? "" : "One letter, B to Z: A is the problem as written",
        });
        return letter ? this.command(status.path, ["--version", letter.trim().toUpperCase()])() : undefined;
      },
    };
  }

  /** @param {any} status */
  assignmentGroup(status) {
    const { path: file, files } = status;
    const roster = this.roster(file);
    /** @type {any[]} */
    const steps = status.problems.map((problem) => ({
      id: `part:${file}:${problem.path}:${problem.version}`, ...this.standing(problem),
      label: `${problem.name}${problem.version ? `, version ${problem.version}` : ""}`,
      tooltip: "Builds the problem by itself, for its solution. The assignment's own build comes after.",
      command: problem.version ? this.command(problemFolder(problem), ["--version", problem.version]) : this.command(problem.path),
    }));
    steps.push(
      {
        id: `roster:${file}`, label: roster ? "Numbered copies for" : "Numbered copies for a class list…", icon: "organization", input: true,
        note: roster ? path.basename(roster) : "", clear: roster ? () => this.kit.memory.update(`roster:${file}`, undefined) : undefined,
        tooltip: "A list of names, one a line or a CSV file. The build makes a numbered copy for each, with the name on its cover, and "
          + "puts the copies beside the list, not with the course's files.",
        act: async () => {
          const picked = await vscode.window.showOpenDialog({ title: "The class list", openLabel: "Use This List",
            filters: { Names: ["csv", "txt"] }, defaultUri: vscode.Uri.file(path.dirname(roster ?? file)) });
          if (picked?.length) await this.kit.memory.update(`roster:${file}`, picked[0].fsPath);
        },
      },
      {
        id: `assignment:${file}`, label: "Build the assignment", ...standing(status, this.kit.ago),
        tooltip: "Makes each problem's student version and rubric, the worksheet with its cover page, and the assignment's rubric.",
        command: this.command(file, roster ? ["--roster", roster] : []),
      },
      ...toCheck(`assignment:${file}`, status.state === "built" ? status.warnings : [], () => openFile(file)),
      openStep(`open:${file}`, { "assignment file": file, ...files }, path.dirname(file)));
    return { id: `assignment:${file}`, label: status.name, note: "the assignment", tooltip: file, steps };
  }

  /** The class list chosen for an assignment, if it's still there @param {string} file */
  roster(file) {
    const chosen = this.kit.memory.get(`roster:${file}`);
    return typeof chosen === "string" && fs.existsSync(chosen) ? chosen : undefined;
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

/** The problem's folder, of a version's status (`…/Fin/Versions/B`) or of one not made yet (`…/Fin`) @param {any} status */
function problemFolder(status) {
  const above = path.dirname(status.path);
  return path.basename(above) === "Versions" ? path.dirname(above) : status.path;
}

module.exports = { Build, problemFolder };
