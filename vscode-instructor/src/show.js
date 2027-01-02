// @ts-check
// Steps the views share: what a build made, and what it said to check
"use strict";

const path = require("path");
const vscode = require("vscode");

/** Text as Markdown shows it, brackets and all @param {string} text */
const escaped = (text) => text.replace(/[\\`*_{}[\]()#+.!|<>-]/g, "\\$&");

/** A build's state as a step's @param {any} status @param {(time: number) => string} ago */
function standing(status, ago) {
  if (status.state === "error") return { state: "problem", note: status.why };
  if (status.state === "missing") return { state: "todo", note: status.why || "not built yet" };
  if (status.state === "stale") return { state: "stale", note: status.why };
  const n = status.warnings.length;
  if (n) return { state: "look", note: `${n} to check` };
  return { state: "done", note: status.when ? ago(Date.parse(status.when)) : "" };
}

/**
 * Lines to look at, each opening a file
 * @param {string} id @param {string[]} lines @param {() => any} act @param {number} most
 */
function toCheck(id, lines, act, most = 6) {
  const steps = lines.slice(0, most).map((line, n) => (
    { id: `${id}:check${n}`, label: "Check", state: "look", note: line, tooltip: escaped(line), act }));
  if (lines.length > most)
    steps.push({ id: `${id}:more`, label: `${lines.length - most} more to check`, state: "look", note: "list them", tooltip: "",
      act: () => showText(lines.map((l) => `- ${l}`).join("\n")) });
  return steps;
}

/** Show a list in a tab of its own, not a file @param {string} content */
async function showText(content) {
  await vscode.window.showTextDocument(await vscode.workspace.openTextDocument({ content, language: "markdown" }), { preview: true });
}

/** @param {string} file @param {number} [line] */
async function openFile(file, line) {
  const uri = vscode.Uri.file(file);
  if (line === undefined) await vscode.commands.executeCommand("vscode.open", uri);
  else await vscode.window.showTextDocument(uri, { selection: new vscode.Range(line, 0, line, 0) });
}

/** Open a file or folder in the program the system has for it: Excel, a PDF reader @param {string} file */
async function openOutside(file) {
  if (!(await vscode.env.openExternal(vscode.Uri.file(file)))) await openFile(file);
}

/**
 * A step that offers the files a build made
 * @param {string} id @param {{[name: string]: string}} files @param {string} folder @param {(file: string) => any} open
 */
function openStep(id, files, folder, open = openFile) {
  const names = Object.keys(files);
  return {
    id, label: "Open…", icon: "folder-opened", note: names.join(", "), tooltip: `\`${folder}\``,
    act: async () => {
      const picked = await vscode.window.showQuickPick([
        ...names.map((name) => ({ label: name[0].toUpperCase() + name.slice(1), description: path.relative(folder, files[name]), file: files[name] })),
        { label: "Its folder", description: folder, file: "" }], { title: "Open" });
      if (!picked) return;
      if (picked.file) await open(picked.file);
      else await vscode.commands.executeCommand("revealFileInOS", vscode.Uri.file(Object.values(files)[0] ?? folder));
    },
  };
}

module.exports = { escaped, standing, toCheck, openStep, openFile, openOutside, showText };
