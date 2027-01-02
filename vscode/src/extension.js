// @ts-check
"use strict";

const vscode = require("vscode");
const { Kilojoule, findPython } = require("./backend");
const { Checker } = require("./checks");
const { EquationNumbers } = require("./equations");
const { Footnotes } = require("./footnotes");
const { Figures } = require("./figures");
const { Plots } = require("./plots");
const { Properties } = require("./properties");
const { Formulas } = require("./formulas");
const { Homework } = require("./homework");
const { Target } = require("./notebook");
const { Settings } = require("./settings");
const { Snippets } = require("./snippets");
const { StepsView, ago, agreed } = require("./steps");
const { Session } = require("./view");

/** @param {vscode.ExtensionContext} context */
function activate(context) {
  const log = vscode.window.createOutputChannel("kiloJoule", { log: true });
  const kilojoule = new Kilojoule(log);
  const target = new Target();
  const session = new Session(kilojoule, target);
  const formulas = new Formulas(context, session);
  const snippets = new Snippets(context, session);
  const figures = new Figures(context, session);
  const properties = new Properties(context, session);
  const plots = new Plots(context, session);
  const homework = new Homework(context, session);
  const equations = new EquationNumbers();
  const footnotes = new Footnotes(session);
  const settings = new Settings(session, () => {
    homework.view.refresh();
    footnotes.refresh();
  });

  // the notebook's setup() line can change as it's written: look again a
  // moment after the last change
  /** @type {NodeJS.Timeout | undefined} */
  let waiting;
  const soon = (wait) => {
    clearTimeout(waiting);
    waiting = setTimeout(() => {
      session.refresh();
      homework.view.refresh();
      settings.view.refresh();
      footnotes.refresh();
    }, wait);
  };

  context.subscriptions.push(
    log, kilojoule, target, homework, settings, equations, footnotes,
    { dispose: () => clearTimeout(waiting) },
    ...[formulas, snippets, figures, properties, plots].flatMap((view) => {
      const id = `kilojoule.${view.page.id}`;
      return [
        view,
        vscode.window.registerWebviewViewProvider(id, view, { webviewOptions: { retainContextWhenHidden: true } }),
        vscode.commands.registerCommand(`${id}.open`, () => vscode.commands.executeCommand(`${id}.focus`)),
        vscode.commands.registerCommand(`${id}.openWindow`, () => view.open(true)),
        vscode.commands.registerCommand(`${id}.openTab`, () => view.open(false)),
      ];
    }),
    vscode.commands.registerCommand("kilojoule.insertSetup", () => session.insertSetup()),
    vscode.commands.registerCommand("kilojoule.restart", () => session.restart().then(() => settings.checkAll())),
    vscode.commands.registerCommand("kilojoule.choosePython", () => vscode.extensions.getExtension("ms-python.python")
      ? vscode.commands.executeCommand("python.setInterpreter")
      : vscode.commands.executeCommand("workbench.action.openSettings", "kilojoule.pythonPath")),
    vscode.commands.registerCommand("kilojoule.homework.open", () => vscode.commands.executeCommand("kilojoule.homework.focus")),
    vscode.workspace.onDidSaveNotebookDocument(() => homework.view.refresh()),
    target.changed.event(() => soon(100)),
    vscode.workspace.onDidChangeNotebookDocument((e) => {
      if (e.notebook === target.notebook?.notebook && (e.contentChanges.length || e.cellChanges.some((c) => c.document))) soon(1500);
    }),
    vscode.workspace.onDidChangeConfiguration((e) => (e.affectsConfiguration("kilojoule.pythonPath") || e.affectsConfiguration("kilojoule.homework")) && soon(100)),
  );

  // another Python chosen in the Python extension
  const python = vscode.extensions.getExtension("ms-python.python");
  if (python)
    Promise.resolve(python.isActive ? python.exports : python.activate()).then((api) => {
      const changed = api?.environments?.onDidChangeActiveEnvironmentPath;
      if (changed) context.subscriptions.push(changed(() => soon(100)));
    }, () => {});

  return {
    // for the instructor's extension (vscode-instructor/), which asks for this number
    api: 1, StepsView, Checker, Kilojoule, findPython, ago, agreed, target,
    formulas, snippets, figures, properties, plots, homework, settings, equations, footnotes, session, kilojoule, // for the tests
  };
}

function deactivate() {}

module.exports = { activate, deactivate };
