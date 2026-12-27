// The part of tools/vscode_pictures.py that runs inside VS Code: it opens each
// picture's notebook and view when asked, and says when that's done. What's
// asked is a file, next.json, in the folder KJ_PICTURES names; "quit" ends it.
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

exports.run = async () => {
  const folder = process.env.KJ_PICTURES;
  const asked = path.join(folder, "next.json");
  await vscode.extensions.getExtension("johnfmaddox.kilojoule").activate();
  /** which of the side bar's views are there: all, to start with */
  const shown = Object.fromEntries(["formulas", "snippets", "figures", "properties", "plots", "homework", "settings"].map((v) => [v, true]));
  for (;;) {
    if (!fs.existsSync(asked)) {
      await sleep(200);
      continue;
    }
    const next = JSON.parse(fs.readFileSync(asked, "utf8"));
    fs.unlinkSync(asked);
    if (next.quit) return;
    try {
      await vscode.commands.executeCommand("workbench.action.closeAllEditors");
      await vscode.commands.executeCommand("workbench.action.closeAuxiliaryBar").then(undefined, () => {});
      await vscode.commands.executeCommand("workbench.action.closePanel").then(undefined, () => {});
      const notebook = await vscode.workspace.openNotebookDocument(vscode.Uri.file(path.join(folder, "work", next.notebook)));
      const editor = await vscode.window.showNotebookDocument(notebook);
      await vscode.commands.executeCommand(`kilojoule.${next.view}.open`);
      // the view alone in the side bar, with room to read it
      for (const view of Object.keys(shown)) {
        if (shown[view] === (view === next.view)) continue;
        await vscode.commands.executeCommand(`kilojoule.${view}.toggleVisibility`);
        shown[view] = !shown[view];
      }
      await vscode.commands.executeCommand(`kilojoule.${next.view}.focus`);
      for (let i = 0; i < next.wider; i++) await vscode.commands.executeCommand("workbench.action.increaseViewWidth");
      await vscode.window.showNotebookDocument(notebook);
      const at = new vscode.NotebookRange(next.show, next.show + 1);
      editor.selection = new vscode.NotebookRange(notebook.cellCount - 1, notebook.cellCount);
      editor.revealRange(at, vscode.NotebookEditorRevealType.AtTop);
      fs.writeFileSync(path.join(folder, "ready"), "ok");
    } catch (error) {
      fs.writeFileSync(path.join(folder, "ready"), String(error?.stack ?? error));
    }
  }
};
