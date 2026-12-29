// @ts-check
// Runs in the notebook's own page, beside VS Code's renderer for HTML
// outputs, such as the table kj.states.display() shows: tables.js says why.

import { extend } from "./tables.js";

/** @param {any} context VS Code's, for a notebook renderer */
export async function activate(context) {
  const builtin = await context.getRenderer("vscode.builtin-renderer");
  // the Markdown renderer is asked for when a table needs it: each renderer
  // waits for its additions, so these mustn't wait for each other
  if (builtin) extend(builtin, () => context.getRenderer("vscode.markdown-it-renderer"));
}
