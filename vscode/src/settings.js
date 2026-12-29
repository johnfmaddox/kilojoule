// @ts-check
// The Settings view, and help with writing a settings file: the
// kilojoule.toml files that apply to the notebook in use, what they set,
// and what's wrong with them (kilojoule/settings/)
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { Checker, range } = require("./checks");
const { StepsView } = require("./steps");
const { settings: groups } = require("../media/groups");

/**
 * @typedef {import("./steps").Step} Step
 * @typedef {import("./steps").Group} Group
 */

const NAMES = ["kilojoule.toml", "bank.toml", "problem.toml", "grading.toml"];
const FILES = NAMES.map((name) => ({ scheme: "file", pattern: `**/${name}` }));
const KINDS = {
  table: vscode.CompletionItemKind.Module, key: vscode.CompletionItemKind.Property, value: vscode.CompletionItemKind.Value,
};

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
    this.checker = new Checker(ours, (document) => this.ask(document, "settings.check"));
    this.watching = [
      this.view, this.checker,
      vscode.commands.registerCommand("kilojoule.settings.open", () => vscode.commands.executeCommand("kilojoule.settings.focus")),
      vscode.commands.registerCommand("kilojoule.settings.own", () => this.openOwn()),
      vscode.languages.registerCompletionItemProvider(FILES, {
        provideCompletionItems: (document, position) => this.complete(document, position),
      }, "[", ".", "\"", "'", "=", " ", "{"),
      vscode.languages.registerHoverProvider(FILES, { provideHover: (document, position) => this.hover(document, position) }),
      vscode.workspace.onDidSaveTextDocument((document) => void (ours(document) && this.saved())),
    ];
  }

  // ------------------------------------------------------------- the view

  /** @returns {Promise<Group[]>} */
  async read() {
    const { uri, cells, document } = this.target;
    if (!uri && !vscode.workspace.workspaceFolders?.length) return [];
    let listed;
    try {
      await this.kilojoule.use(uri, cells);
      const folder = uri?.scheme === "file" ? path.dirname(uri.fsPath) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
      listed = groups.groups(await this.kilojoule.ask("settings.show"), { notebook: document?.uri.fsPath, folder });
    } catch (error) {
      listed = groups.trouble(String(error?.message ?? error), { do: "choose-python" });
    }
    // each step of the list both extensions read, as this one does it
    return listed.map((group) => ({ ...group, steps: group.steps.map((step) => ({ ...step, act: () => this.act(step.act, document) })) }));
  }

  /** @param {{do: string, [more: string]: any}} act @param {vscode.NotebookDocument | undefined} document */
  act(act, document) {
    switch (act.do) {
      case "show": return show(act.file, act.line);
      case "setup-line": return document && showSetup(document);
      case "insert-setup": return this.session.insertSetup();
      case "make": return this.make(act.file, act.own);
      case "choose": return this.choose(act, document);
      case "put": return document && this.put(act, document);
      case "choose-python": return vscode.commands.executeCommand("kilojoule.choosePython");
    }
    return undefined;
  }

  /**
   * Pick a setting's value from a list, and do what the pick says
   * @param {{title?: string, now?: string, items?: {label: string, detail: string, current: boolean, act: {do: string}}[]}} act
   * @param {vscode.NotebookDocument | undefined} document
   */
  async choose({ title, now, items = [] }, document) {
    const picked = await vscode.window.showQuickPick(
      items.map((item) => ({ label: item.label, description: item.current ? "now" : "", detail: item.detail, item })),
      { title, placeHolder: `Now: ${now}` });
    if (picked && !picked.item.current) await this.act(picked.item.act, document);
  }

  /** Write a setting into the notebook's setup() line @param {{key?: string, value?: any}} act @param {vscode.NotebookDocument} document */
  async put({ key, value }, document) {
    const cells = document.getCells().filter((c) => c.kind === vscode.NotebookCellKind.Code);
    try {
      const { cell, text } = await this.kilojoule.ask("settings.put", { cells: cells.map((c) => c.document.getText()), key, value });
      const changed = cells[cell];
      if (text === changed.document.getText()) return;
      const edit = new vscode.WorkspaceEdit();
      edit.replace(changed.document.uri, new vscode.Range(0, 0, changed.document.lineCount, 0), text);
      if (!(await vscode.workspace.applyEdit(edit))) throw new Error("The notebook can't be edited.");
      // (not waited for: the list is drawn again meanwhile)
      vscode.window.showInformationMessage("It's in the notebook's setup() line now, and applies when that cell runs again.", "Run the Cell")
        .then((yes) => yes && vscode.commands.executeCommand("notebook.cell.execute",
          { ranges: [{ start: changed.index, end: changed.index + 1 }], document: document.uri }));
    } catch (error) {
      vscode.window.showErrorMessage(`The setting couldn't be changed: ${error?.message ?? error}`);
    }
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

  checkAll() {
    return this.checker.checkAll();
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
    for (const w of this.watching) w.dispose();
  }
}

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
