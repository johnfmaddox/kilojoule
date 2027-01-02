// @ts-check
// Footnotes in a notebook's Markdown. media/footnotes.js, in the notebook's
// page, writes them; this tells it what the page doesn't know: the notes in
// the notebook's other cells, and which marks the notebook uses, kiloJoule's
// display.note_marks: symbols, letters or numbers
"use strict";

const vscode = require("vscode");

const RENDERER = "kilojoule.footnotes"; // its name in package.json

/** Where a notebook has a footnote, its mark or its note, in order: Markdown
 * cells by their text, and outputs by their ID, which the page has too
 * @param {vscode.NotebookDocument} notebook @returns {{ id?: string, text?: string }[]} */
function places(notebook) {
  const noted = (/** @type {string} */ text) => /\[\^[^\s[\]^]+\]/.test(text);
  return notebook.getCells().flatMap((cell) => {
    const text = cell.document.getText();
    if (cell.kind === vscode.NotebookCellKind.Markup) return noted(text) ? [{ text }] : [];
    return cell.outputs
      .filter(({ items }) => items.some(({ mime, data }) => mime === "text/markdown" && noted(new TextDecoder().decode(data))))
      .map((output) => ({ id: /** @type {any} */ (output).id })); // (VS Code's types leave it out)
  });
}

class Footnotes {
  /** @param {import("./view").Session} session */
  constructor(session) {
    this.kilojoule = session.kilojoule;
    this.target = session.target;
    this.messaging = vscode.notebooks.createRendererMessaging(RENDERER);
    /** @type {WeakMap<vscode.NotebookDocument, string>} the marks each notebook uses */
    this.marks = new WeakMap();
    /** @type {WeakMap<vscode.NotebookDocument, string>} the places each notebook's pages were told of */
    this.told = new WeakMap();
    /** @type {Map<vscode.NotebookDocument, NodeJS.Timeout>} */
    this.waiting = new Map();
    this.watching = [
      this.messaging.onDidReceiveMessage(({ editor }) => void this.opened(editor)),
      vscode.workspace.onDidChangeNotebookDocument(({ notebook, contentChanges, cellChanges }) => {
        const markup = vscode.NotebookCellKind.Markup;
        if (contentChanges.length || cellChanges.some((c) => c.outputs || (c.document && c.cell.kind === markup))) this.soon(notebook);
      }),
    ];
  }

  /** A notebook's page has just opened: maybe the one that started the extension, which nothing else tells of
   * @param {vscode.NotebookEditor} editor */
  opened(editor) {
    this.tell(editor);
    return this.refresh();
  }

  /** @param {vscode.NotebookEditor} editor */
  tell(editor) {
    const { notebook } = editor;
    const now = places(notebook);
    this.told.set(notebook, JSON.stringify(now));
    return this.messaging.postMessage({ marks: this.marks.get(notebook) ?? "symbols", places: now }, editor);
  }

  /** @param {vscode.NotebookDocument} notebook */
  tellAll(notebook) {
    for (const editor of vscode.window.visibleNotebookEditors) if (editor.notebook === notebook) this.tell(editor);
  }

  /** Tell a notebook's pages of its footnotes, if they changed, once a run of changes is over
   * @param {vscode.NotebookDocument} notebook */
  soon(notebook) {
    clearTimeout(this.waiting.get(notebook));
    this.waiting.set(notebook, setTimeout(() => {
      this.waiting.delete(notebook);
      if (JSON.stringify(places(notebook)) !== (this.told.get(notebook) ?? "[]")) this.tellAll(notebook);
    }, 50));
  }

  /** Look up the marks of the notebook in use, if it has a footnote: kiloJoule needn't run for one that hasn't */
  async refresh() {
    const { document, uri, cells } = this.target;
    if (!document || !places(document).length) return;
    let marks = "symbols";
    try {
      await this.kilojoule.use(uri, cells);
      /** @type {{ notebook: { applied: { key: string, value: string }[] } | null }} */
      const { notebook } = await this.kilojoule.ask("settings.show");
      const value = notebook?.applied.find(({ key }) => key === "display.note_marks")?.value; // as TOML: in quotes
      if (value) marks = value.replace(/^["']|["']$/g, "");
    } catch {
      return; // no kiloJoule to ask, which the views say
    }
    if ((this.marks.get(document) ?? "symbols") === marks) return;
    this.marks.set(document, marks);
    this.tellAll(document);
  }

  dispose() {
    for (const timer of this.waiting.values()) clearTimeout(timer);
    for (const w of this.watching) w.dispose();
  }
}

module.exports = { Footnotes, places };
