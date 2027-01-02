// @ts-check
// The notebook in use, and putting code in it
"use strict";

const vscode = require("vscode");

/**
 * The notebook and text editor used last. A view's own focus leaves VS Code
 * with no active notebook, so the last one is remembered.
 */
class Target {
  constructor() {
    /** @type {vscode.NotebookEditor | undefined} */
    this.notebook = vscode.window.activeNotebookEditor;
    /** @type {vscode.TextEditor | undefined} */
    this.text = usable(vscode.window.activeTextEditor);
    /** @type {vscode.NotebookDocument | undefined} */
    this.hidden = undefined; // the notebook used last, while no editor shows it
    this.changed = new vscode.EventEmitter();
    this.watching = [
      this.changed,
      vscode.window.onDidChangeActiveNotebookEditor((editor) => {
        if (!editor || editor === this.notebook) return;
        this.notebook = editor;
        this.text = this.hidden = undefined;
        this.changed.fire(undefined);
      }),
      vscode.window.onDidChangeActiveTextEditor((editor) => {
        if (!usable(editor)) return;
        this.text = editor;
        if (!inNotebook(editor)) this.hidden = undefined;
        if (!inNotebook(editor) && this.notebook) {
          this.notebook = undefined; // a Python file is in use now
          this.changed.fire(undefined);
        }
      }),
      vscode.window.onDidChangeVisibleNotebookEditors((editors) => {
        if (this.notebook && editors.includes(this.notebook)) return;
        const document = this.notebook?.notebook ?? this.hidden;
        if (!document) return;
        // its tab was hidden or closed, or it's back: opening the page in a
        // window hides the notebook for a moment
        const had = this.notebook;
        this.notebook = editors.find((e) => e.notebook === document);
        this.hidden = this.notebook || document.isClosed ? undefined : document;
        if (!had !== !this.notebook) this.changed.fire(undefined);
      }),
      vscode.workspace.onDidCloseNotebookDocument((document) => {
        if (document !== this.hidden) return;
        this.hidden = undefined;
        this.changed.fire(undefined);
      }),
    ];
  }

  /** The notebook in use, even while another tab hides it (its settings file, say) */
  get document() {
    return this.notebook?.notebook ?? (this.hidden?.isClosed ? undefined : this.hidden);
  }

  /** The notebook or Python file in use */
  get uri() {
    return this.document?.uri ?? this.text?.document.uri;
  }

  /** The text of its code cells (a Python file is one cell) */
  get cells() {
    if (this.document)
      return this.document.getCells()
        .filter((c) => c.kind === vscode.NotebookCellKind.Code).map((c) => c.document.getText());
    return this.text ? [this.text.document.getText()] : [];
  }

  /** The editor whose cursor code can go at, if one is open */
  get cursor() {
    const editor = usable(vscode.window.activeTextEditor) ?? this.text;
    if (!editor || editor.document.isClosed || !vscode.window.visibleTextEditors.includes(editor)) return undefined;
    if (this.notebook && !this.notebook.notebook.getCells().some((c) => c.document === editor.document)) return undefined;
    return editor;
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

/** @param {vscode.TextEditor | undefined} editor */
function usable(editor) {
  return editor?.document.languageId === "python" ? editor : undefined;
}

/** @param {vscode.TextEditor | undefined} editor */
function inNotebook(editor) {
  return editor?.document.uri.scheme === "vscode-notebook-cell";
}

/**
 * Put a snippet at the cursor
 * @param {vscode.TextEditor} editor @param {string} snippet
 */
async function insertAtCursor(editor, snippet) {
  const cell = vscode.window.visibleNotebookEditors.flatMap((n) => n.notebook.getCells().map((c) => ({ n, c })))
    .find(({ c }) => c.document === editor.document);
  if (cell) await focusCell(cell.n, cell.c.index);
  else await vscode.window.showTextDocument(editor.document, { viewColumn: editor.viewColumn });
  const now = await editorOf(editor.document);
  return (now ?? editor).insertSnippet(new vscode.SnippetString(snippet));
}

/**
 * Put code in new cells below the one selected, the last ready to fill in. A
 * selected cell with nothing in it is used for the last.
 * @param {vscode.NotebookEditor} editor
 * @param {{snippet: string, text: string}[]} cells
 */
async function insertCells(editor, cells) {
  const notebook = editor.notebook;
  const selected = editor.selections.at(-1);
  let index = notebook.cellCount;
  if (selected && notebook.cellCount) index = Math.min(selected.end, notebook.cellCount);
  const at = index > 0 && index <= notebook.cellCount ? notebook.cellAt(index - 1) : undefined;
  const empty = !!at && !!selected && !selected.isEmpty && at.kind === vscode.NotebookCellKind.Code && !at.document.getText().trim();
  if (empty) index -= 1;
  const code = cells[cells.length - 1];
  const made = [...cells.slice(0, -1).map((c) => c.text), ...(empty ? [] : [""])]
    .map((text) => new vscode.NotebookCellData(vscode.NotebookCellKind.Code, text, "python"));
  if (made.length) {
    const edit = new vscode.WorkspaceEdit();
    edit.set(notebook.uri, [vscode.NotebookEdit.insertCells(index, made)]);
    if (!(await vscode.workspace.applyEdit(edit))) throw new Error("The notebook can't be edited.");
  }
  index += cells.length - 1;
  const document = notebook.cellAt(index).document;
  await focusCell(editor, index);
  const open = await editorOf(document);
  const everything = new vscode.Range(0, 0, document.lineCount, 0);
  if (open && (await open.insertSnippet(new vscode.SnippetString(code.snippet), everything))) return;
  // the cell didn't open for editing: the text, with nothing to tab through
  const edit = new vscode.WorkspaceEdit();
  edit.replace(document.uri, everything, code.text);
  await vscode.workspace.applyEdit(edit);
}

/** Open a cell for editing @param {vscode.NotebookEditor} editor @param {number} index */
async function focusCell(editor, index) {
  const range = new vscode.NotebookRange(index, index + 1);
  const shown = await vscode.window.showNotebookDocument(editor.notebook, { viewColumn: editor.viewColumn, selections: [range] });
  shown.revealRange(range, vscode.NotebookEditorRevealType.InCenterIfOutsideViewport);
  await vscode.commands.executeCommand("notebook.cell.edit");
}

/** A document's editor, once it's the active one @param {vscode.TextDocument} document */
async function editorOf(document) {
  for (let i = 0; i < 40; i++) {
    const editor = vscode.window.activeTextEditor;
    if (editor?.document === document) return editor;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  return undefined;
}

module.exports = { Target, insertAtCursor, insertCells };
