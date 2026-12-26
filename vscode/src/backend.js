// @ts-check
// kiloJoule's side of the extension: `python -m kilojoule.editor`, asked a
// line of JSON at a time (kilojoule/editor.py)
"use strict";

const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");
const readline = require("readline");
const vscode = require("vscode");

/** The kilojoule.editor protocol this extension speaks */
const PROTOCOL = 1;

/** A problem the user can fix, with what the view offers to do about it */
class SetupError extends Error {
  /** @param {string} message @param {string} [action] */
  constructor(message, action = "python") {
    super(message);
    this.action = action;
  }
}

/**
 * The Python to run for a notebook: the setting, the Python extension's,
 * or a .venv in the notebook's folder or one above it
 * @param {vscode.Uri | undefined} uri
 */
async function findPython(uri) {
  const set = vscode.workspace.getConfiguration("kilojoule", uri).get("pythonPath", "").trim();
  if (set) return set;
  const extension = vscode.extensions.getExtension("ms-python.python");
  if (extension) {
    try {
      const api = extension.isActive ? extension.exports : await extension.activate();
      const chosen = api.environments.getActiveEnvironmentPath(uri);
      const found = await api.environments.resolveEnvironment(chosen);
      const file = found?.executable?.uri?.fsPath;
      // the Python extension falls back on a system Python, which a .venv beats
      if (file && (found.environment || !venvPython(uri))) return file;
    } catch {
      // an older Python extension: look for ourselves
    }
  }
  const venv = venvPython(uri);
  if (venv) return venv;
  return process.platform === "win32" ? "python" : "python3";
}

/** @param {vscode.Uri | undefined} uri */
function venvPython(uri) {
  const inside = process.platform === "win32" ? ["Scripts", "python.exe"] : ["bin", "python"];
  let folder = uri?.scheme === "file" ? path.dirname(uri.fsPath) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  while (folder) {
    const file = path.join(folder, ".venv", ...inside);
    if (fs.existsSync(file)) return file;
    const above = path.dirname(folder);
    if (above === folder) break;
    folder = above;
  }
  return undefined;
}

/** A running kilojoule.editor */
class Backend {
  /** @param {string} python @param {vscode.LogOutputChannel} log */
  constructor(python, log) {
    this.python = python;
    this.log = log;
    this.next = 1;
    /** @type {Map<number, {resolve: (value: any) => void, reject: (error: Error) => void}>} */
    this.waiting = new Map();
    this.said = "";
    /** @type {Error | undefined} */
    this.failed = undefined;
    log.info(`starting ${python} -m kilojoule.editor`);
    // -P: a folder named kilojoule beside the notebook doesn't hide the package
    this.process = spawn(python, ["-P", "-X", "utf8", "-m", "kilojoule.editor"], { windowsHide: true });
    this.process.on("error", (error) => this.end(new SetupError(`Python didn't start (${python}): ${error.message}`)));
    // "close", not "exit": what it said last has been read by then
    /** @type {Promise<void>} */
    this.closed = new Promise((resolve) => {
      this.process.on("close", (code) => {
        this.end(this.why(code));
        resolve();
      });
      this.process.on("error", () => resolve());
    });
    this.process.stdin.on("error", () => {}); // "close" says why
    this.process.stderr.setEncoding("utf8").on("data", (text) => {
      this.said = (this.said + text).slice(-4000);
      log.debug(text.trimEnd());
    });
    readline.createInterface({ input: this.process.stdout }).on("line", (line) => this.answer(line));
  }

  /** Why it stopped, from what it said @param {number | null} code */
  why(code) {
    if (/No module named '?kilojoule\.editor/.test(this.said))
      return new SetupError(`The kiloJoule in ${this.python} is too old for this extension. Update it: pip install --upgrade kilojoule`, "retry");
    if (/No module named '?kilojoule/.test(this.said))
      return new SetupError(`kiloJoule isn't installed in ${this.python}. Choose the notebook's Python, or install kiloJoule in this one: pip install kilojoule`);
    if (/unknown option -P|Unknown option: -P/i.test(this.said))
      return new SetupError(`${this.python} is too old for kiloJoule, which needs Python 3.14.`);
    const last = this.said.trim().split("\n").pop();
    return new SetupError(`kiloJoule stopped (${code ?? "ended"})${last ? `: ${last}` : ""}`, "retry");
  }

  /** @param {Error} error */
  end(error) {
    if (this.failed) return;
    this.failed = error;
    this.log.info(error.message);
    for (const { reject } of this.waiting.values()) reject(error);
    this.waiting.clear();
  }

  /** @param {string} line */
  answer(line) {
    let reply;
    try {
      reply = JSON.parse(line);
    } catch {
      this.log.warn(`not an answer: ${line}`);
      return;
    }
    const asked = this.waiting.get(reply.id);
    this.waiting.delete(reply.id);
    if (reply.error !== undefined) asked?.reject(new Error(reply.error));
    else asked?.resolve(reply.result);
  }

  /** @param {string} method @param {object} [params] @returns {Promise<any>} */
  ask(method, params = {}) {
    if (this.failed) return Promise.reject(this.failed);
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.process.stdin.write(JSON.stringify({ id, method, params }) + "\n");
    });
  }

  dispose() {
    this.end(new Error("closed"));
    this.process.stdin.end(); // it ends when its input does
  }
}

/**
 * The backend for the notebook in use: started when first asked, and
 * again when the notebook's Python is another
 */
class Kilojoule {
  /** @param {vscode.LogOutputChannel} log */
  constructor(log) {
    this.log = log;
    /** @type {Backend | undefined} */
    this.backend = undefined;
    /** @type {Promise<any>} */
    this.last = Promise.resolve();
    /** @type {Promise<void> | undefined} */
    this.paused = undefined;
    this.resume = () => {};
  }

  /**
   * Stop, and don't start again until `resume()`: what's asked meanwhile
   * waits. For replacing the software a running Python has open.
   */
  async pause() {
    if (this.paused) return;
    this.paused = new Promise((resolve) => {
      this.resume = () => {
        this.paused = undefined;
        this.resume = () => {};
        resolve();
      };
    });
    const { backend } = this;
    this.stop();
    if (!backend) return;
    const slow = setTimeout(() => backend.process.kill(), 5000);
    await backend.closed;
    clearTimeout(slow);
  }

  /**
   * Answer for this notebook from now on
   * @param {vscode.Uri | undefined} uri @param {string[]} cells
   * @returns {Promise<any>} what `context` answers, with `python` and `version`
   */
  use(uri, cells) {
    // one at a time, so the last notebook asked about is the one in use
    const done = this.last.then(() => this._use(uri, cells));
    this.last = done.catch(() => {});
    return done;
  }

  /** Have this file's Python ready to ask, with no notebook read @param {vscode.Uri | undefined} uri */
  start(uri) {
    const done = this.last.then(() => this._start(uri));
    this.last = done.catch(() => {});
    return done;
  }

  /** @param {vscode.Uri | undefined} uri */
  async _start(uri) {
    await this.paused;
    const python = await findPython(uri);
    let started = false;
    if (!this.backend || this.backend.failed || this.backend.python !== python) {
      this.backend?.dispose();
      this.backend = new Backend(python, this.log);
      this.hello = await this.backend.ask("hello");
      started = true;
      if (this.hello.protocol !== PROTOCOL)
        throw new SetupError(
          this.hello.protocol > PROTOCOL
            ? `kiloJoule ${this.hello.version} needs a newer kiloJoule extension.`
            : `kiloJoule ${this.hello.version} is too old for this extension.`, "retry");
    }
    return { python, started };
  }

  /** @param {vscode.Uri | undefined} uri @param {string[]} cells */
  async _use(uri, cells) {
    const { python, started } = await this._start(uri);
    const folder = uri?.scheme === "file" ? path.dirname(uri.fsPath) : vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    const context = await this.backend.ask("context", { folder, cells });
    return { ...context, changed: context.changed || started, python, version: this.hello.version };
  }

  /** @param {string} method @param {object} [params] @returns {Promise<any>} */
  async ask(method, params) {
    await this.last;
    if (!this.backend) throw new SetupError("kiloJoule isn't running.", "retry");
    return this.backend.ask(method, params);
  }

  /** Whether there's one to ask */
  get running() {
    return !!this.backend && !this.backend.failed;
  }

  stop() {
    this.backend?.dispose();
    this.backend = undefined;
  }

  dispose() {
    this.stop();
  }
}

module.exports = { Kilojoule, SetupError, findPython, venvPython };
