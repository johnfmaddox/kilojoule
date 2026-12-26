// @ts-check
// The file the views are about: the notebook used last, or an assignment,
// course or grading file opened since
"use strict";

const path = require("path");
const vscode = require("vscode");

/** The kind of file its front matter makes it @param {vscode.TextDocument} document @returns {"course" | "assignment" | "grading" | ""} */
function kindOf(document) {
  if (document.uri.scheme === "file" && path.basename(document.uri.fsPath) === "grading.toml") return "grading";
  if (document.uri.scheme !== "file" || !/\.md$/i.test(document.uri.fsPath)) return "";
  const front = /^---[ \t]*\r?\n([^]*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|$)/.exec(document.getText())?.[1] ?? "";
  return /^contents[ \t]*:/m.test(front) ? "course" : /^problems[ \t]*:/m.test(front) ? "assignment" : "";
}

/** @param {vscode.TextDocument} document */
const courseOrAssignment = (document) => /course|assignment/.test(kindOf(document));

class Subject {
  /** @param {any} target the students' extension's: the notebook in use */
  constructor(target) {
    this.target = target;
    /** @type {string | undefined} */
    this.assignment = undefined; // an assignment file used since the notebook was
    /** @type {string | undefined} */
    this.course = undefined; // a course file, likewise
    /** @type {string | undefined} */
    this.grading = undefined; // a grading file, likewise
    /** @type {string | undefined} */
    this.notebook = target.document?.uri.fsPath;
    this.changed = new vscode.EventEmitter();
    this.watching = [
      this.changed,
      target.changed.event(() => {
        const notebook = this.target.document?.uri.fsPath;
        if (notebook !== this.notebook && notebook) this.assignment = undefined; // hidden, it's still the one in use
        this.notebook = notebook;
        this.changed.fire(undefined);
      }),
      vscode.window.onDidChangeActiveNotebookEditor((editor) => {
        if (!editor || !this.assignment) return;
        this.assignment = undefined; // back to the notebook
        this.changed.fire(undefined);
      }),
      vscode.window.onDidChangeActiveTextEditor((editor) => this.look(editor)),
    ];
    this.look(vscode.window.activeTextEditor);
  }

  /** @param {vscode.TextEditor | undefined} editor */
  look(editor) {
    const kind = editor ? kindOf(editor.document) : "";
    if (!editor || !kind || this[kind] === editor.document.uri.fsPath) return;
    this[kind] = editor.document.uri.fsPath;
    this.changed.fire(undefined);
  }

  /** What's being built: a notebook, or an assignment file */
  get file() {
    return this.assignment ?? (this.notebook?.endsWith(".ipynb") ? this.notebook : undefined);
  }

  /** The open notebook of this path @param {string} file @returns {vscode.NotebookDocument | undefined} */
  open(file) {
    return vscode.workspace.notebookDocuments.find((n) => n.uri.scheme === "file" && path.relative(n.uri.fsPath, file) === "");
  }

  /** Where to look for a course file */
  get folder() {
    return this.file ? path.dirname(this.file) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

module.exports = { Subject, courseOrAssignment, kindOf };
