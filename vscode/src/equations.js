// @ts-check
// Equation numbers that run through a notebook. VS Code starts each block of
// equations again from (1); media/equations.js, in the notebook's page, counts
// on from the equations above, which this tells it: the page itself has only
// the outputs that have been scrolled to
"use strict";

const vscode = require("vscode");

const RENDERER = "kilojoule.equation-numbers"; // its name in package.json
/** the environments whose lines are numbered (`align*` isn't) */
const NUMBERED = /\\begin\s*\{(align|alignat|equation|gather)\}/;
/** an output shows the first of these that it has, as VS Code chooses */
const SHOWN = ["text/html", "image/svg+xml", "text/latex", "text/markdown"];

/** The notebook's outputs and Markdown cells with numbered equations, in order
 * @param {vscode.NotebookDocument} notebook @returns {{ id?: string, text: string }[]} */
function pieces(notebook) {
  return notebook.getCells().flatMap((cell) => {
    if (cell.kind === vscode.NotebookCellKind.Markup) return [{ text: cell.document.getText() }];
    return cell.outputs.map((output) => {
      const items = SHOWN.map((mime) => output.items.find((item) => item.mime === mime));
      const item = items.find((i) => i);
      const text = item && /latex|markdown/.test(item.mime) ? new TextDecoder().decode(item.data) : "";
      return { id: /** @type {any} */ (output).id, text }; // the ID the page has too, though VS Code's types leave it out
    });
  }).filter(({ text }) => NUMBERED.test(text));
}

class EquationNumbers {
  constructor() {
    this.messaging = vscode.notebooks.createRendererMessaging(RENDERER);
    /** @type {Map<vscode.NotebookDocument, NodeJS.Timeout>} */
    this.waiting = new Map();
    this.watching = [
      // the page has just opened
      this.messaging.onDidReceiveMessage(({ editor }) => void this.messaging.postMessage({ pieces: pieces(editor.notebook) }, editor)),
      vscode.workspace.onDidChangeNotebookDocument(({ notebook, contentChanges, cellChanges }) => {
        const markup = vscode.NotebookCellKind.Markup;
        if (contentChanges.length || cellChanges.some((c) => c.outputs || (c.document && c.cell.kind === markup))) this.soon(notebook);
      }),
    ];
  }

  /** Send a notebook's equations, once a run of changes is over @param {vscode.NotebookDocument} notebook */
  soon(notebook) {
    clearTimeout(this.waiting.get(notebook));
    this.waiting.set(notebook, setTimeout(() => {
      this.waiting.delete(notebook);
      const message = { pieces: pieces(notebook) };
      for (const editor of vscode.window.visibleNotebookEditors)
        if (editor.notebook === notebook) this.messaging.postMessage(message, editor);
    }, 50));
  }

  dispose() {
    for (const timer of this.waiting.values()) clearTimeout(timer);
    for (const w of this.watching) w.dispose();
  }
}

module.exports = { EquationNumbers, pieces };
