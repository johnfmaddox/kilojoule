// @ts-check
// The Settings view, and help with writing a settings file: the
// kilojoule.toml files that apply to the notebook in use, what they set,
// and what's wrong with them (kilojoule/settings.py)
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { StepsView } = require("./steps");

/**
 * @typedef {import("./steps").Step} Step
 * @typedef {import("./steps").Group} Group
 */

const NAMES = ["kilojoule.toml", "bank.toml", "problem.toml"];
const FILES = NAMES.map((name) => ({ scheme: "file", pattern: `**/${name}` }));
const KINDS = {
  table: vscode.CompletionItemKind.Module, key: vscode.CompletionItemKind.Property, value: vscode.CompletionItemKind.Value,
};
const ICONS = { profiles: "bookmark", conventions: "law", homework: "checklist", problems: "library", grading: "edit" };

class Settings {
  /**
   * @param {import("./view").Session} session
   * @param {() => any} [onSaved] what else to do when a settings file is saved
   */
  constructor(session, onSaved = () => {}) {
    this.session = session;
    this.onSaved = onSaved;
    this.kilojoule = session.kilojoule;
    this.target = session.target;
    this.view = new StepsView("kilojoule.settings", () => this.read(), session.kilojoule.log);
    this.marks = vscode.languages.createDiagnosticCollection("kilojoule");
    /** @type {Map<string, NodeJS.Timeout>} */
    this.waiting = new Map();
    this.watching = [
      this.view, this.marks,
      vscode.commands.registerCommand("kilojoule.settings.open", () => vscode.commands.executeCommand("kilojoule.settings.focus")),
      vscode.commands.registerCommand("kilojoule.settings.own", () => this.openOwn()),
      vscode.languages.registerCompletionItemProvider(FILES, {
        provideCompletionItems: (document, position) => this.complete(document, position),
      }, "[", ".", "\"", "'", "=", " ", "{"),
      vscode.languages.registerHoverProvider(FILES, { provideHover: (document, position) => this.hover(document, position) }),
      vscode.workspace.onDidOpenTextDocument((document) => void this.check(document)),
      vscode.workspace.onDidChangeTextDocument(({ document }) => ours(document) && this.soon(document)),
      vscode.workspace.onDidSaveTextDocument((document) => void (ours(document) && this.saved())),
      vscode.workspace.onDidCloseTextDocument((document) => this.marks.delete(document.uri)),
    ];
    this.checkAll();
  }

  // ------------------------------------------------------------- the view

  /** @returns {Promise<Group[]>} */
  async read() {
    const { uri, cells, document } = this.target;
    if (!uri && !vscode.workspace.workspaceFolders?.length) return [];
    let now;
    try {
      await this.kilojoule.use(uri, cells);
      now = await this.kilojoule.ask("settings.show");
    } catch (error) {
      const why = String(error?.message ?? error);
      return [{ id: "trouble", label: "Settings", steps: [{
        id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: why, tooltip: why,
        act: () => vscode.commands.executeCommand("kilojoule.choosePython") }] }];
    }
    const groups = now.files.map((file) => fileGroup(file));
    if (document) groups.unshift(this.notebookGroup(document, now.notebook));
    /** @type {Step[]} */
    const missing = [];
    const folder = uri?.scheme === "file" ? path.dirname(uri.fsPath) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    if (folder && !now.files.some((f) => !f.own))
      missing.push({ id: "new-course", label: "Make one for this folder…", icon: "new-file", note: "units, a textbook, homework",
        tooltip: `Settings for the notebooks in \`${folder}\` and the folders in it, to be used by those that name its profile.`,
        act: () => this.make(path.join(folder, "kilojoule.toml"), false) });
    if (!now.files.some((f) => f.own))
      missing.push({ id: "new-own", label: "Make my own…", icon: "account", note: "how results look, in every notebook",
        tooltip: `Your own settings, for every notebook on this computer: \`${now.own}\``, act: () => this.openOwn() });
    if (missing.length) groups.push({ id: "new", label: "No file yet", steps: missing });
    return groups;
  }

  /** What the notebook's setup() line gives it @param {vscode.NotebookDocument} document @param {any} now @returns {Group} */
  notebookGroup(document, now) {
    /** @type {Step[]} */
    const steps = [];
    const setup = () => showSetup(document);
    if (!now) {
      steps.push({ id: "setup", label: "No setup() line yet", icon: "info", note: "insert the setup cell",
        tooltip: "Until the notebook has one, kiloJoule's defaults apply.", act: () => this.session.insertSetup() });
    } else {
      if (now.profile)
        steps.push(now.at
          ? { id: "profile", label: `Profile ${now.profile}`, icon: "bookmark", note: `from ${short(now.at.file)}`,
            tooltip: `\`${now.at.file}\``, act: () => show(now.at.file, now.at.line) }
          : { id: "profile", label: `Profile ${now.profile}`, state: "look", note: "no settings file here defines it",
            tooltip: "`setup()` warns, and goes on with the preset's defaults. Click to see the line.", act: setup });
      for (const { key, value, doc, source, at } of now.applied)
        steps.push({ id: `set:${key}`, label: key, icon: "symbol-property", note: value,
          tooltip: `${doc}\n\nFrom ${source === "profile" ? `the profile \`${now.profile}\`` : source === "preset" ? `the preset \`${now.preset}\``
            : source === "setup()" ? "the notebook's `setup()`" : source || "kiloJoule"}.`,
          act: at ? () => show(at.file, at.line) : setup });
    }
    return { id: "notebook", label: "This notebook", note: path.basename(document.uri.fsPath, ".ipynb"), tooltip: document.uri.fsPath, steps };
  }

  /** Write a new settings file and open it @param {string} file @param {boolean} own */
  async make(file, own) {
    if (!fs.existsSync(file)) {
      const { text } = await this.kilojoule.ask("settings.template", { own });
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, text, { flag: "wx" }); // never over one that's there
    }
    await show(file, 0);
  }

  async openOwn() {
    try {
      if (!this.kilojoule.running) await this.kilojoule.use(this.target.uri, this.target.cells);
      const { own } = await this.kilojoule.ask("settings.show");
      await this.make(own, true);
      await this.view.refresh();
    } catch (error) {
      vscode.window.showErrorMessage(`Your settings file couldn't be opened: ${error?.message ?? error}`);
    }
  }

  // ------------------------------------------------------------- writing one

  /**
   * Ask kiloJoule about a file being written. Nothing is said if it can't
   * answer: the views say what's wrong with Python
   * @param {vscode.TextDocument} document @param {string} method @param {object} [more]
   */
  async ask(document, method, more = {}) {
    try {
      if (!this.kilojoule.running) await this.kilojoule.use(this.target.uri ?? document.uri, this.target.cells);
      return await this.kilojoule.ask(method, { path: document.uri.fsPath, text: document.getText(), ...more });
    } catch (error) {
      this.kilojoule.log.info(`${method}: ${error?.message ?? error}`);
      return undefined;
    }
  }

  /** Look a file over once the typing stops @param {vscode.TextDocument} document */
  soon(document) {
    const key = document.uri.toString();
    clearTimeout(this.waiting.get(key));
    this.waiting.set(key, setTimeout(() => {
      this.waiting.delete(key);
      this.check(document);
    }, 400));
  }

  /** Mark what's wrong with it @param {vscode.TextDocument} document */
  async check(document) {
    if (!ours(document)) return;
    const { version } = document;
    const told = await this.ask(document, "settings.check");
    if (!told || document.isClosed || document.version !== version) return;
    this.marks.set(document.uri, told.findings.map(({ message, severity, start, end }) => {
      const mark = new vscode.Diagnostic(range(start, end), message,
        severity === "error" ? vscode.DiagnosticSeverity.Error : vscode.DiagnosticSeverity.Warning);
      mark.source = "kiloJoule";
      return mark;
    }));
  }

  checkAll() {
    return Promise.all(vscode.workspace.textDocuments.map((document) => this.check(document)));
  }

  /** What one says can matter to another, and to the notebook */
  async saved() {
    await this.checkAll();
    this.onSaved();
    await this.session.refresh();
    await this.view.refresh();
  }

  /** @param {vscode.TextDocument} document @param {vscode.Position} position */
  async complete(document, position) {
    const told = await this.ask(document, "settings.complete", { line: position.line, column: position.character });
    return told?.items.map(({ label, kind, insert, start, end, detail, doc }, n) => {
      const item = new vscode.CompletionItem(label, KINDS[kind]);
      item.insertText = new vscode.SnippetString(insert);
      item.range = range(start, end);
      item.detail = detail;
      item.documentation = new vscode.MarkdownString(doc);
      item.sortText = String(n).padStart(4, "0");
      // what's typed is matched with this: with a quote if one was typed
      const typed = document.getText(new vscode.Range(item.range.start, position));
      const plain = label.replace(/^"(.*)"$/, "$1");
      item.filterText = /^["']/.test(typed) ? typed[0] + plain : typed.startsWith("[") || kind !== "table" ? plain : label.replace(/^\[+/, "");
      return item;
    });
  }

  /** @param {vscode.TextDocument} document @param {vscode.Position} position */
  async hover(document, position) {
    const told = await this.ask(document, "settings.hover", { line: position.line, column: position.character });
    return told ? new vscode.Hover(new vscode.MarkdownString(told.text), range(told.start, told.end)) : undefined;
  }

  dispose() {
    for (const w of this.waiting.values()) clearTimeout(w);
    for (const w of this.watching) w.dispose();
  }
}

/** A settings file's group: what's wrong with it, then what's in it @param {any} file @returns {Group} */
function fileGroup(file) {
  const id = (what) => `${file.path}:${what}`;
  const wrong = file.findings.length;
  /** @type {Step[]} */
  const steps = file.findings.map((f, n) => ({
    id: id(`finding${n}`), label: `Line ${f.start[0] + 1}`, state: f.severity === "error" ? "problem" : "look", note: f.message,
    tooltip: escaped(f.message), act: () => show(file.path, f.start[0]) }));
  for (const s of file.sections) {
    const [kind, name] = s.path;
    steps.push({
      id: id(s.name), label: kind === "profiles" ? `Profile ${name}` : kind === "conventions" ? `Convention ${name}` : `[${s.name}]`,
      icon: s.applies ? ICONS[kind] ?? "settings" : "circle-slash", note: s.applies ? s.text : "does nothing here",
      tooltip: s.applies ? `\`${s.text}\`` : "See what's wrong with this file, above.", act: () => show(file.path, s.line) });
  }
  if (!steps.length) steps.push({ id: id("empty"), label: "Nothing set", icon: "dash", act: () => show(file.path, 0) });
  return { id: `file:${file.path}`, label: file.own ? "My own settings" : short(file.path),
    note: wrong ? `${wrong} to look at` : file.own ? "every notebook" : "", tooltip: file.path, steps };
}

/** Text as Markdown shows it, brackets and all @param {string} text */
const escaped = (text) => text.replace(/[\\`*_{}[\]()#+.!|<>-]/g, "\\$&");

/** A settings file by its folder's name @param {string} file */
const short = (file) => `${path.basename(path.dirname(file))}/${path.basename(file)}`;

/** @param {[number, number]} start @param {[number, number]} end */
const range = (start, end) => new vscode.Range(start[0], start[1], end[0], end[1]);

/** @param {vscode.TextDocument} document */
const ours = (document) => document.uri.scheme === "file" && NAMES.includes(path.basename(document.uri.fsPath));

/** @param {string} file @param {number} line */
async function show(file, line) {
  const document = await vscode.workspace.openTextDocument(vscode.Uri.file(file));
  await vscode.window.showTextDocument(document, { selection: new vscode.Range(line, 0, line, 0) });
}

/** The notebook's setup() cell @param {vscode.NotebookDocument} document */
async function showSetup(document) {
  const editor = await vscode.window.showNotebookDocument(document);
  const cell = document.getCells().findLast((c) => c.kind === vscode.NotebookCellKind.Code && /\bsetup\s*\(/.test(c.document.getText()));
  if (!cell) return;
  const at = new vscode.NotebookRange(cell.index, cell.index + 1);
  editor.selection = at;
  editor.revealRange(at, vscode.NotebookEditorRevealType.InCenterIfOutsideViewport);
}

module.exports = { Settings };
