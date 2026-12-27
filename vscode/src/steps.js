// @ts-check
// A workflow as a list of steps, each with its state, that run command lines
// in a terminal (roadmap feature 24, D166)
"use strict";

const vscode = require("vscode");
const { ago } = require("../media/groups");

/**
 * How a step stands. done: nothing to do. look: it ran, and there's
 * something to look at. stale: what it was made from has changed. todo:
 * never run. problem: it can't run. checking: being looked up.
 * @typedef {"done" | "look" | "stale" | "todo" | "problem" | "checking"} State
 *
 * @typedef {object} Step
 * @property {string} id one per tree
 * @property {string} label
 * @property {State} [state] none for an action (`act`), which has no state
 * @property {string} [note] beside the label
 * @property {string} [tooltip] Markdown
 * @property {string} [icon] an action's
 * @property {() => Promise<Command | undefined>} [command] what to run;
 *   `undefined` when the user decided not to
 * @property {() => any} [act] what clicking does, if not run a command
 * @property {boolean} [input] it changes what the group's steps are made from
 * @property {() => any} [clear] what its X does
 * @property {string[]} [covers] steps this one also does, which **Run all** leaves out
 * @property {boolean} [always] **Run all** runs it even if it's done
 *
 * @typedef {{program: string, args: string[], cwd: string, after?: () => any}} Command
 * @typedef {{id: string, label: string, note?: string, tooltip?: string, steps: Step[]}} Group
 */

const ICONS = {
  done: ["pass", "testing.iconPassed"], look: ["warning", "list.warningForeground"],
  stale: ["history", "list.warningForeground"], todo: ["circle-large-outline"],
  problem: ["error", "testing.iconFailed"], checking: ["loading~spin"], running: ["loading~spin"],
};

/** @implements {vscode.TreeDataProvider<Group | Step>} */
class StepsView {
  /**
   * @param {string} id the view's
   * @param {() => Promise<Group[]>} read how things stand now
   * @param {vscode.LogOutputChannel} log
   */
  constructor(id, read, log) {
    this.id = id;
    this.read = read;
    this.log = log;
    /** @type {Group[]} */
    this.groups = [];
    /** @type {string | undefined} */
    this.running = undefined; // a step's key
    /** @type {Map<string, string>} */
    this.failed = new Map(); // the keys of steps that didn't finish: why
    this.batch = false;
    /** @type {StepsView[]} */
    this.beside = []; // views whose steps write the same files: one runs at a time
    /** @type {vscode.EventEmitter<undefined>} */
    this.changed = new vscode.EventEmitter();
    this.onDidChangeTreeData = this.changed.event;
    this.tree = vscode.window.createTreeView(id, { treeDataProvider: this });
    this.reading = Promise.resolve();
    this.watching = [
      this.tree, this.changed,
      this.tree.onDidChangeVisibility(({ visible }) => void (visible && this.refresh())),
      vscode.commands.registerCommand(`${id}.run`, (step) => this.run(step)),
      vscode.commands.registerCommand(`${id}.runAll`, (group) => this.runAll(group)),
      vscode.commands.registerCommand(`${id}.clear`, (step) => this.clear(step)),
      vscode.commands.registerCommand(`${id}.refresh`, () => this.refresh()),
    ];
  }

  /** Look again at how things stand @param {boolean} [unseen] even if the view isn't open */
  refresh(unseen = false) {
    if (!this.tree.visible && !unseen) return this.reading;
    const done = this.reading.then(async () => {
      this.groups = await this.read();
      this.changed.fire(undefined);
    });
    this.reading = done.catch((error) => this.log.warn(`${this.id}: ${error?.stack ?? error}`));
    return this.reading;
  }

  // ------------------------------------------------------------- the tree

  /** @param {Group | Step} [element] */
  getChildren(element) {
    if (!element) return this.groups;
    return "steps" in element ? element.steps : [];
  }

  /** @param {Group | Step} element */
  getTreeItem(element) {
    if ("steps" in element) {
      const item = new vscode.TreeItem(element.label, vscode.TreeItemCollapsibleState.Expanded);
      item.id = element.id;
      item.description = element.note;
      item.tooltip = element.tooltip;
      item.contextValue = element.steps.some((s) => s.command) ? "group" : "";
      return item;
    }
    const item = new vscode.TreeItem(element.label);
    item.id = element.id;
    const key = this.key(element);
    const running = this.running === key;
    const failed = this.failed.get(key);
    const state = running ? "running" : failed ? "problem" : element.state;
    const [icon, color] = state ? ICONS[state] : [element.icon ?? "chevron-right"];
    item.iconPath = new vscode.ThemeIcon(icon, color ? new vscode.ThemeColor(color) : undefined);
    item.description = running ? "running, in the terminal" : failed ?? element.note;
    item.tooltip = element.tooltip ? new vscode.MarkdownString(element.tooltip) : undefined;
    item.accessibilityInformation = { label: [element.label, item.description || state].filter(Boolean).join(", ") };
    item.contextValue = [element.command ? "run" : "act", element.clear ? "clear" : ""].filter(Boolean).join(" ");
    item.command = { command: `${this.id}.run`, title: element.label, arguments: [element] };
    return item;
  }

  /** @param {string} id @returns {Step | undefined} */
  step(id) {
    return this.groups.flatMap((g) => g.steps).find((s) => s.id === id);
  }

  /** A step's key: another notebook's step of the same id is another @param {Step} step */
  key(step) {
    return `${this.groupOf(step)?.id}/${step.id}`;
  }

  /** @param {Step} step */
  groupOf(step) {
    return this.groups.find((g) => g.steps.some((s) => s.id === step.id));
  }

  /** What a group's steps are made from has changed: how they failed no longer matters @param {Step} step */
  forget(step) {
    for (const s of this.groupOf(step)?.steps ?? []) this.failed.delete(this.key(s));
  }

  // ------------------------------------------------------------- running

  /** Run a step, or do what clicking it does @param {Step | undefined} step @returns {Promise<boolean>} whether it finished */
  async run(step) {
    if (!step) return false;
    if (step.act) {
      await step.act();
      if (step.input) this.forget(step);
      await this.refresh(true);
      return true;
    }
    if (this.busy()) return false;
    return this.execute(step);
  }

  busy() {
    if (![this, ...this.beside].some((view) => view.running || view.batch)) return false;
    vscode.window.showInformationMessage("A step is running. Wait for it to finish, or end it in its terminal.");
    return true;
  }

  /** @param {Step} step @returns {Promise<boolean>} */
  async execute(step) {
    const key = this.key(step);
    this.running = key;
    this.failed.delete(key);
    this.changed.fire(undefined);
    let code;
    try {
      const command = await step.command?.();
      if (!command) return false; // the user decided not to
      try {
        code = await this.inTerminal(step, command);
      } finally {
        await command.after?.();
      }
      if (code !== 0) this.failed.set(key, code === undefined ? "ended before it finished" : "didn't finish: see the terminal");
    } catch (error) {
      this.failed.set(key, "couldn't start");
      this.log.warn(`${step.id}: ${error?.stack ?? error}`);
      vscode.window.showErrorMessage(`${step.label}: ${error?.message ?? error}`);
    } finally {
      this.running = undefined;
      await this.refresh(true);
    }
    return code === 0;
  }

  /** @param {Step} step @param {Command} command @returns {Promise<number | undefined>} its exit code */
  async inTerminal(step, { program, args, cwd }) {
    const scope = vscode.workspace.getWorkspaceFolder(vscode.Uri.file(cwd)) ?? vscode.TaskScope.Workspace;
    // a program and its arguments, not a line for a shell: no quoting to get wrong
    const task = new vscode.Task({ type: "kilojoule", step: step.id }, scope, step.label, "kiloJoule",
      new vscode.ProcessExecution(program, args, { cwd }), []);
    task.presentationOptions = {
      reveal: vscode.TaskRevealKind.Always, panel: vscode.TaskPanelKind.Dedicated, clear: true, focus: false, showReuseMessage: false,
    };
    /** @type {vscode.Disposable[]} */
    const listening = [];
    try {
      return await new Promise((resolve, reject) => {
        const ours = ({ execution: { task: { definition: d } } }) => d.type === "kilojoule" && d.step === step.id;
        listening.push(
          vscode.tasks.onDidEndTaskProcess((e) => void (ours(e) && resolve(e.exitCode))),
          // a program that never started has no process to end
          vscode.tasks.onDidEndTask((e) => void (ours(e) && setTimeout(() => resolve(undefined), 1000))));
        vscode.tasks.executeTask(task).then(undefined, reject);
      });
    } finally {
      for (const l of listening) l.dispose();
    }
  }

  /** Run a group's steps that aren't done, in order, until one doesn't finish @param {Group | undefined} group */
  async runAll(group) {
    if (!group || this.busy()) return;
    this.batch = true;
    try {
      const did = new Set();
      // twice through: what a step brings can put an earlier one out of date
      for (const first of [true, false]) {
        for (const { id } of group.steps) {
          const step = await this.settled(id);
          if (!step?.command || !this.due(step, first) || (did.has(id) && step.state !== "stale")) continue;
          const steps = this.groups.find((g) => g.id === group.id)?.steps ?? [];
          if (steps.some((s) => s !== step && s.covers?.includes(id) && this.due(s, first))) continue;
          did.add(id);
          if (!(await this.execute(step))) return;
        }
      }
      if (!did.size) vscode.window.setStatusBarMessage(`${group.label}: everything's done`, 4000);
    } finally {
      this.batch = false;
    }
  }

  /** A step, once its state is known @param {string} id */
  async settled(id) {
    for (const end = Date.now() + 60000; this.step(id)?.state === "checking" && Date.now() < end;)
      await new Promise((resolve) => setTimeout(resolve, 100));
    return this.step(id);
  }

  /** @param {Step} step @param {boolean} first */
  due(step, first) {
    return this.failed.has(this.key(step)) || (first && !!step.always) || step.state === "stale" || step.state === "todo";
  }

  /** @param {Step | undefined} step */
  async clear(step) {
    if (!step?.clear) return;
    await step.clear();
    this.forget(step);
    await this.refresh(true);
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

/** Ask before doing something @param {string} message @param {string} yes the button's words */
async function agreed(message, yes) {
  return (await vscode.window.showWarningMessage(message, { modal: true }, yes)) === yes;
}

/**
 * What runs a step of the list both extensions read (media/groups.js): its `run`, as a command line
 * @param {{module: string, args: string[], cwd: string, confirm?: {message: string, yes: string}}} run
 * @param {{python: () => Promise<string>, save: () => Promise<any>, after?: () => any}} how the Python to
 *   run it with, saving what it reads, and what to do when it's over
 * @returns {() => Promise<Command | undefined>}
 */
function commandOf(run, { python, save, after }) {
  return async () => {
    if (run.confirm && !(await agreed(run.confirm.message, run.confirm.yes))) return undefined;
    await save();
    return { program: await python(), args: ["-P", "-m", run.module, ...run.args], cwd: run.cwd, after };
  };
}

module.exports = { StepsView, ago, agreed, commandOf };
