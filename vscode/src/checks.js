// @ts-check
// Marking what's wrong with a file as it's written (kilojoule/settings.py)
"use strict";

const vscode = require("vscode");

/** @param {[number, number]} start @param {[number, number]} end */
const range = (start, end) => new vscode.Range(start[0], start[1], end[0], end[1]);

/** Asks kiloJoule about files as they're opened and edited, and marks what it finds */
class Checker {
  /**
   * @param {(document: vscode.TextDocument) => boolean} ours which files
   * @param {(document: vscode.TextDocument) => Promise<{findings: any[]} | undefined>} ask
   */
  constructor(ours, ask) {
    this.ours = ours;
    this.ask = ask;
    this.marks = vscode.languages.createDiagnosticCollection("kilojoule");
    /** @type {Map<string, NodeJS.Timeout>} */
    this.waiting = new Map();
    this.watching = [
      this.marks,
      vscode.workspace.onDidOpenTextDocument((document) => void this.check(document)),
      vscode.workspace.onDidChangeTextDocument(({ document }) => ours(document) && this.soon(document)),
      vscode.workspace.onDidCloseTextDocument((document) => this.marks.delete(document.uri)),
    ];
    this.checkAll();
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

  /** @param {vscode.TextDocument} document */
  async check(document) {
    if (!this.ours(document)) return;
    const { version } = document;
    const told = await this.ask(document);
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

  dispose() {
    for (const w of this.waiting.values()) clearTimeout(w);
    for (const w of this.watching) w.dispose();
  }
}

module.exports = { Checker, range };
