// @ts-check
// The Grade view: from students' work to what goes back to them
// (kilojoule/grading/)
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { escaped, openFile, openOutside, openStep, showText, toCheck } = require("./show");

const GRADING = ["-P", "-m", "kilojoule", "grading"];
const FILE = "grading.toml";

class Grade {
  /** @param {any} kit */
  constructor(kit) {
    this.kit = kit;
    this.view = new kit.StepsView("kilojoule-instructor.grade", () => this.read(), kit.log);
    this.watching = [
      this.view,
      vscode.commands.registerCommand("kilojoule-instructor.grade.open", () => vscode.commands.executeCommand("kilojoule-instructor.grade.focus")),
      vscode.commands.registerCommand("kilojoule-instructor.grade.choose", () => this.choose()),
      vscode.commands.registerCommand("kilojoule-instructor.grade.start", () => this.start()),
      // back from Excel, or from marking a packet
      vscode.window.onDidChangeWindowState(({ focused }) => void (focused && !this.view.running && this.view.refresh())),
    ];
  }

  /** @param {string} method @param {any} params */
  ask(method, params) {
    return this.kit.kilojoule.ask(method, params);
  }

  /** The grading file: one opened, else one in or above the folder in use, else the one used last, else any here */
  async file() {
    const { subject, memory } = this.kit;
    const kept = memory.get("grading");
    if (subject.grading && fs.existsSync(subject.grading)) {
      if (kept !== subject.grading) await memory.update("grading", subject.grading);
      return subject.grading;
    }
    const found = subject.folder ? (await this.ask("grading.files", { folder: subject.folder })).files : [];
    const inside = found.find((f) => !path.relative(path.dirname(f), subject.folder).startsWith(".."));
    return inside ?? (typeof kept === "string" && fs.existsSync(kept) ? kept : found[0]);
  }

  /** Start the Python for a file @param {string} file */
  python(file) {
    return this.kit.kilojoule.start(vscode.Uri.file(pythonFor(file)));
  }

  get here() {
    return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? this.kit.subject.folder;
  }

  async choose() {
    const folder = this.here;
    let found = [];
    try {
      if (folder) {
        await this.python(path.join(folder, "notebook.ipynb"));
        found = (await this.ask("grading.files", { folder })).files;
      }
    } catch (error) {
      this.kit.log.info(`grading.files: ${error?.message ?? error}`);
    }
    const kept = this.kit.memory.get("grading");
    if (typeof kept === "string" && fs.existsSync(kept) && !found.some((f) => path.relative(f, kept) === "")) found.push(kept);
    const picked = await vscode.window.showQuickPick([
      ...found.map((file) => ({ label: path.basename(path.dirname(file)), description: path.dirname(file), file, start: false })),
      { label: "Another folder…", description: "one with a grading.toml", file: "", start: false },
      { label: "Start grading…", description: "make a folder to grade in", file: "", start: true }], { title: "The folder to grade in" });
    if (!picked) return;
    if (picked.start) return void (await this.start());
    const file = picked.file || (await vscode.window.showOpenDialog({ title: "A grading.toml", filters: { "Grading file": ["toml"] },
      defaultUri: folder ? vscode.Uri.file(folder) : undefined }))?.[0]?.fsPath;
    if (file) await this.use(file);
  }

  /** @param {string} file */
  async use(file) {
    this.kit.subject.grading = file;
    await this.kit.memory.update("grading", file);
    await this.view.refresh(true);
  }

  /** Make a grading folder for an assignment */
  async start() {
    const { subject } = this.kit;
    const from = subject.file && fs.existsSync(subject.file) ? subject.file : undefined;
    const assignment = (await vscode.window.showOpenDialog({
      title: "What's graded: an assignment file, or a problem's notebook", openLabel: "Grade This",
      filters: { "Assignment or problem": ["md", "ipynb"] }, defaultUri: from || this.here ? vscode.Uri.file(from ?? this.here) : undefined,
    }))?.[0]?.fsPath;
    if (!assignment) return;
    const folder = (await vscode.window.showOpenDialog({
      title: "The folder to grade in: it will hold student records, so keep it out of the course's files",
      openLabel: "Grade Here", canSelectFiles: false, canSelectFolders: true,
    }))?.[0]?.fsPath;
    if (!folder) return;
    if (fs.existsSync(path.join(folder, FILE))) return void (await this.use(path.join(folder, FILE)));
    const list = ["Roster.csv", "names.txt"].some((name) => [folder, path.dirname(folder)].some((f) => fs.existsSync(path.join(f, name))))
      ? undefined : (await vscode.window.showOpenDialog({
        title: "The class list, if you have one: names one a line, or a CSV file with a name column", openLabel: "Use This List",
        filters: { "Class list": ["csv", "txt"] }, defaultUri: vscode.Uri.file(folder),
      }))?.[0]?.fsPath;
    try {
      await this.python(assignment);
      const made = await this.ask("grading.new", { assignment, folder, students: list ?? null });
      await this.use(made.path);
      await openFile(made.path);
      await vscode.commands.executeCommand("kilojoule-instructor.grade.focus");
    } catch (error) {
      vscode.window.showErrorMessage(String(error?.message ?? error));
    }
  }

  /** How things stand: the view's groups */
  async read() {
    const { subject, memory } = this.kit;
    const where = subject.grading ?? memory.get("grading") ?? (subject.folder && path.join(subject.folder, "notebook.ipynb"));
    if (!where) return [];
    let file, now;
    try {
      await this.python(where);
      file = await this.file();
      if (!file) return [];
      if (file !== where) await this.python(file);
      now = await this.ask("grading.show", { path: file });
    } catch (error) {
      const why = String(error?.message ?? error);
      return [{ id: "trouble", label: "Grading", steps: [{ id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: why, tooltip: why,
        act: () => vscode.commands.executeCommand("kilojoule.choosePython") }] }];
    }
    return [this.about(file, now), ...now.groups.map((g) => this.group(file, now, g))];
  }

  /** What's graded, and what's wrong with its file @param {string} file @param {any} now */
  about(file, now) {
    const steps = [
      { id: "file", label: "Grading file", icon: "gear", note: FILE, tooltip: "What's graded, and where students' work is.", act: () => openFile(file) },
      ...now.findings.map((f, n) => ({
        id: `finding${n}`, label: `Line ${f.start[0] + 1}`, state: f.severity === "error" ? "problem" : "look",
        note: f.message, tooltip: escaped(f.message), act: () => openFile(file, f.start[0]) })),
      { id: "folder", label: "Open its folder", icon: "folder-opened", note: now.folder, tooltip: `\`${now.folder}\``, act: () => openOutside(now.folder) },
    ];
    if (now.repository)
      steps.push({ id: "repository", label: "This folder is in a repository", state: "look", note: path.basename(now.repository),
        tooltip: `Student records shouldn't be: git could commit and push them. Move the folder out of \`${now.repository}\`.`,
        act: () => openOutside(now.folder) });
    return { id: `grading:${file}`, label: now.name, note: now.numbered ? "numbered copies" : "", tooltip: now.assignment ?? file, steps };
  }

  /** @param {string} file @param {any} now @param {any} group */
  group(file, now, group) {
    const steps = [];
    /** @type {{[name: string]: string}} */
    const made = {};
    for (const s of group.steps) {
      const step = {
        id: `grade:${s.id}`, label: s.label, state: s.state, tooltip: escaped(s.help),
        note: s.note || (s.state === "done" && s.when ? this.kit.ago(Date.parse(s.when)) : s.lines.length ? `${s.lines.length} to check` : ""),
      };
      if (s.run) steps.push({ ...step, command: this.command(file, s.id) });
      else if (s.id === "names" && now.unnamed.length) steps.push({ ...step, label: `${s.label}…`, command: () => this.names(file, now, s.open) });
      else steps.push({ ...step, act: () => this.open(s) });
      if (s.lines.length) steps.push(...toCheck(`grade:${s.id}`, s.lines, () => showText(s.lines.map((l) => `- ${l}`).join("\n")), 3));
      for (const at of s.covers.filter((f) => fs.existsSync(f))) made[path.basename(at)] = at;
    }
    if (Object.keys(made).length) steps.push(openStep(`grade:${group.id}:open`, made, now.folder, openOutside));
    return { id: `${group.id}:${file}`, label: group.label, steps };
  }

  /** @param {string} file @param {string} step */
  command(file, step) {
    return async () => ({ program: await this.kit.findPython(vscode.Uri.file(pythonFor(file))), args: [...GRADING, step], cwd: path.dirname(file) });
  }

  /** The files of a step that's done by hand: one is opened, several are offered, a folder by its PDFs @param {any} step */
  async open(step) {
    const files = step.open.flatMap((at) => (!fs.existsSync(at) ? [] : !fs.statSync(at).isDirectory() ? [at]
      : fs.readdirSync(at).filter((f) => /\.pdf$/i.test(f)).map((f) => path.join(at, f))));
    if (!files.length) return void vscode.window.showInformationMessage(step.note ? `${step.label}: ${step.note}.` : step.help);
    const picked = files.length === 1 ? { file: files[0] }
      : await vscode.window.showQuickPick(files.map((file) => ({ label: path.basename(file), file })), { title: step.label });
    if (picked) await openOutside(picked.file);
  }

  /** Give the copies' names, from the covers, one after another until they all have one @param {string} file @param {any} now @param {string[]} open */
  async names(file, now, open) {
    const covers = open.find((f) => f.endsWith(".pdf"));
    if (covers) await openOutside(covers);
    const left = [...now.names];
    for (const [n, copy] of now.unnamed.entries()) {
      const said = { title: `The name on copy ${copy}'s cover (${n + 1} of ${now.unnamed.length})`, ignoreFocusOut: true };
      const name = left.length
        ? await vscode.window.showQuickPick(left, { ...said, placeHolder: "Type part of the name. Esc stops; the names given so far are kept." })
        : await vscode.window.showInputBox({ ...said, prompt: "As in your gradebook. Esc stops; the names given so far are kept." });
      if (!name?.trim()) break;
      await this.ask("grading.name", { path: file, copy, name });
      if (left.includes(name)) left.splice(left.indexOf(name), 1);
    }
    return undefined; // nothing to run, and Run all waits for them
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

/**
 * The file whose Python grades: a grading folder is kept apart from the
 * course, so it's its assignment's, whose environment built it
 * @param {string} file
 */
function pythonFor(file) {
  if (path.basename(file) !== FILE || !fs.existsSync(file)) return file;
  const given = /^[ \t]*assignment[ \t]*=[ \t]*(["'])(.+?)\1/m.exec(fs.readFileSync(file, "utf8"))?.[2];
  const assignment = given && path.resolve(path.dirname(file), given);
  return assignment && fs.existsSync(assignment) ? (fs.statSync(assignment).isDirectory() ? path.join(assignment, "notebook.ipynb") : assignment) : file;
}

module.exports = { Grade, FILE };
