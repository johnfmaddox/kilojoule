// @ts-check
// Footnotes in a notebook's Markdown cells. media/footnotes.js, in the
// notebook's page, draws them; this tells it which marks the notebook uses,
// kiloJoule's display.note_marks: symbols, letters or numbers
"use strict";

const vscode = require("vscode");

const RENDERER = "kilojoule.footnotes"; // its name in package.json

/** Whether a notebook has a footnote for the page to draw: in a Markdown
 * cell, or in text that a cell shows. A %%kilojoule cell draws its own
 * @param {vscode.NotebookDocument} notebook */
const noted = (notebook) => notebook.getCells().some(({ document }) => {
  const text = document.getText();
  return /\[\^[^\s[\]^]+\]:/.test(text) && !/^\s*%%k/.test(text);
});

class Footnotes {
  /** @param {import("./view").Session} session */
  constructor(session) {
    this.kilojoule = session.kilojoule;
    this.target = session.target;
    this.messaging = vscode.notebooks.createRendererMessaging(RENDERER);
    /** @type {WeakMap<vscode.NotebookDocument, string>} the marks each notebook uses */
    this.marks = new WeakMap();
    this.watching = this.messaging.onDidReceiveMessage(({ editor }) => void this.opened(editor));
  }

  /** A notebook's page has just opened: maybe the one that started the extension, which nothing else tells of
   * @param {vscode.NotebookEditor} editor */
  opened(editor) {
    this.tell(editor);
    return this.refresh();
  }

  /** @param {vscode.NotebookEditor} editor */
  tell(editor) {
    return this.messaging.postMessage({ marks: this.marks.get(editor.notebook) ?? "symbols" }, editor);
  }

  /** Look up the marks of the notebook in use, if it has a footnote: kiloJoule needn't run for one that hasn't */
  async refresh() {
    const { document, uri, cells } = this.target;
    if (!document || !noted(document)) return;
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
    for (const editor of vscode.window.visibleNotebookEditors) if (editor.notebook === document) this.tell(editor);
  }

  dispose() {
    this.watching.dispose();
  }
}

module.exports = { Footnotes };
