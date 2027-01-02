// @ts-check
// What every view shares: the notebook they answer for, and a page that can
// be in the side bar, in a tab, or in a window
"use strict";

const vscode = require("vscode");
const { SetupError } = require("./backend");
const { insertCells } = require("./notebook");
const { body } = require("../media/skeleton");

/** The setup cell: the course notebooks' header, with the presets to pick from */
const SETUP = "import kilojoule as kj\nfrom kilojoule.symbols import *\n\n"
  + 'kj.setup(${1|"heat transfer","thermo","fluids","humid air"|})$0';
const SETUP_TEXT = 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup("heat transfer")';

/** The notebook in use, kiloJoule answering for it, and the views told of it */
class Session {
  /**
   * @param {import("./backend").Kilojoule} kilojoule
   * @param {import("./notebook").Target} target
   */
  constructor(kilojoule, target) {
    this.kilojoule = kilojoule;
    this.target = target;
    /** @type {View[]} */
    this.views = [];
    /** @type {object | undefined} */
    this.now = undefined; // what the pages were told last
  }

  /** @param {object} message */
  tell(message) {
    for (const view of this.views) for (const page of view.pages) page.postMessage(message);
  }

  /**
   * Answer for the notebook in use: its Python, its course's formulas and
   * snippets, and its textbook
   * @param {{again?: boolean}} [how] again: tell the pages even if nothing changed
   */
  async refresh({ again = false } = {}) {
    if (!this.views.some((view) => view.pages.size)) return; // nothing shows it: Python needn't run
    if (!this.now) this.tell({ type: "starting" });
    try {
      const context = await this.kilojoule.use(this.target.uri, this.target.cells);
      const about = {
        type: "context", python: context.python, version: context.version, messages: context.messages,
        needsSetup: !!this.target.notebook && !context.imported,
      };
      const changed = again || context.changed || JSON.stringify(about) !== JSON.stringify(this.now);
      this.now = about;
      if (changed) this.tell(about);
    } catch (error) {
      this.now = undefined;
      this.tell(problem(error));
    }
  }

  async restart() {
    this.kilojoule.stop();
    this.now = undefined;
    await this.refresh({ again: true });
  }

  async insertSetup() {
    const editor = this.target.notebook;
    if (!editor) {
      vscode.window.showInformationMessage("Open a notebook to insert the setup cell into.");
      return;
    }
    await insertCells(editor, [{ snippet: SETUP, text: SETUP_TEXT }]);
  }
}

/** A page of what kiloJoule has to search, read and insert */
class View {
  /**
   * @param {vscode.ExtensionContext} context
   * @param {Session} session
   * @param {{id: string, title: string, placeholder: string, search: string, use: string}} page
   *   one of media/skeleton.js's PAGES
   */
  constructor(context, session, page) {
    this.session = session;
    this.kilojoule = session.kilojoule;
    this.target = session.target;
    this.page = page;
    session.views.push(this);
    /** @type {Set<vscode.Webview>} */
    this.pages = new Set();
    /** @type {vscode.WebviewPanel | undefined} */
    this.panel = undefined;
    this.media = vscode.Uri.joinPath(context.extensionUri, "media");
    // VS Code's own styles for what its Markdown makes: math (KaTeX, with
    // its fonts) and code
    /** @type {vscode.Uri[]} */
    this.styles = [];
    for (const [extension, ...path] of [["vscode.markdown-math", "notebook-out", "katex.min.css"],
      ["vscode.markdown-language-features", "media", "highlight.css"]]) {
      const found = vscode.extensions.getExtension(extension);
      if (found) this.styles.push(vscode.Uri.joinPath(found.extensionUri, ...path));
    }
  }

  /** @param {vscode.WebviewView} view */
  resolveWebviewView(view) {
    this.fill(view.webview, view);
    view.onDidChangeVisibility(() => view.visible && this.session.refresh());
  }

  /** @param {vscode.Webview} webview @param {{onDidDispose: vscode.Event<void>}} owner */
  fill(webview, owner) {
    webview.options = { enableScripts: true, localResourceRoots: [this.media, ...this.styles.map((s) => vscode.Uri.joinPath(s, ".."))] };
    webview.onDidReceiveMessage((message) => this.receive(webview, message));
    webview.html = this.html(webview);
    this.pages.add(webview);
    owner.onDidDispose(() => this.pages.delete(webview));
  }

  /** @param {vscode.Webview} webview */
  html(webview) {
    const { id, title } = this.page;
    const uri = (name) => webview.asWebviewUri(vscode.Uri.joinPath(this.media, name));
    const styles = [...this.styles.map((s) => webview.asWebviewUri(s)), uri("page.css")];
    const csp = `default-src 'none'; img-src ${webview.cspSource} data:; font-src ${webview.cspSource}; `
      + `style-src ${webview.cspSource} 'unsafe-inline'; script-src ${webview.cspSource};`;
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
${styles.map((s) => `<link rel="stylesheet" href="${s}">`).join("\n")}
<title>${title}</title>
</head>
<body>
${body(this.page)}
<script src="${uri("page.js")}"></script>
<script src="${uri(`${id}.js`)}"></script>
</body>
</html>`;
  }

  /** The page in a tab beside the notebook, or in a window of its own @param {boolean} window */
  async open(window) {
    if (this.panel) {
      this.panel.reveal();
      return;
    }
    const panel = vscode.window.createWebviewPanel(`kilojoule.${this.page.id}`, this.page.title,
      window ? vscode.ViewColumn.Active : vscode.ViewColumn.Beside, { retainContextWhenHidden: true });
    this.panel = panel;
    panel.iconPath = vscode.Uri.joinPath(this.media, "icon.png");
    panel.onDidDispose(() => (this.panel = undefined));
    this.fill(panel.webview, panel);
    if (!window) return;
    // VS Code has no way to open a page in a window, only to move one there
    try {
      await vscode.commands.executeCommand("workbench.action.moveEditorToNewWindow");
      await vscode.commands.executeCommand("workbench.action.enableCompactAuxiliaryWindow");
      if (vscode.workspace.getConfiguration("kilojoule").get("window.alwaysOnTop"))
        await vscode.commands.executeCommand("workbench.action.toggleWindowAlwaysOnTop");
    } catch (error) {
      this.kilojoule.log.warn(`no window: ${error}`); // still a tab, which works
    }
  }

  /**
   * Open a link from a page: in the browser, or, for a page of the docs when
   * the user asks for it (`kilojoule.docs.inEditor`), in a tab beside the
   * notebook
   * @param {string} href @param {boolean} docs whether it's the docs page of what's shown
   */
  async follow(href, docs) {
    const inEditor = docs && vscode.workspace.getConfiguration("kilojoule").get("docs.inEditor");
    if (!(inEditor && (await this.beside(href)))) await this.browse(vscode.Uri.parse(href));
  }

  /**
   * Show a web page in a tab beside the notebook: in VS Code's integrated
   * browser where it has one (on a desktop), where a tab already on that
   * page is used again, else in its Simple Browser (VS Code in a browser)
   * @param {string} href @returns {Promise<boolean>} false if neither took it
   */
  async beside(href) {
    const ways = [
      ["workbench.action.browser.open", { url: href, openToSide: true, reuseUrlFilter: href.split("#")[0] }],
      ["simpleBrowser.api.open", vscode.Uri.parse(href), { viewColumn: vscode.ViewColumn.Beside }],
    ];
    for (const [command, ...how] of ways) {
      try {
        await vscode.commands.executeCommand(command, ...how);
        return true;
      } catch (error) {
        this.kilojoule.log.debug(`${command}: ${error}`); // not in this VS Code
      }
    }
    return false;
  }

  /** @param {vscode.Uri} uri */
  browse(uri) {
    return vscode.env.openExternal(uri);
  }

  // ------------------------------------------------------- what pages ask

  /** @param {vscode.Webview} page @param {any} message */
  async receive(page, message) {
    try {
      switch (message.type) {
        case "ready":
          page.postMessage({ type: "defaults", ...this.defaults() });
          await this.session.refresh({ again: true });
          break;
        case "find":
          page.postMessage({ type: "found", asked: message.asked, ...(await this.find(message.state)) });
          break;
        case "show":
          page.postMessage({ type: "shown", asked: message.asked, item: await this.show(message.id) });
          break;
        case "insert":
          await this.insert(message);
          break;
        case "copy":
          await vscode.env.clipboard.writeText(await this.copy(message));
          page.postMessage({ type: "copied", button: message.button ?? "copy" });
          break;
        case "open":
          if (/^https?:/.test(message.href)) await this.follow(message.href, !!message.docs);
          break;
        case "ask": {
          // something of the page's own: what went wrong goes back to where it asked
          const { what, asked } = message;
          let told;
          try {
            told = { result: await this.answer(message) };
          } catch (error) {
            if (error instanceof SetupError) throw error;
            told = { error: String(error?.message ?? error) };
          }
          page.postMessage({ type: "answered", what, asked, ...told });
          break;
        }
        case "setup":
          await this.session.insertSetup();
          break;
        case "choosePython":
          await vscode.commands.executeCommand("kilojoule.choosePython");
          break;
        case "retry":
          await this.session.restart();
          break;
      }
    } catch (error) {
      if (error instanceof SetupError) {
        this.session.now = undefined;
        this.session.tell(problem(error));
      } else {
        this.kilojoule.log.warn(`${message.type}: ${error}`);
        page.postMessage({ type: "failed", message: String(error?.message ?? error) });
      }
    }
  }

  // each view's own

  /** What the page starts with @returns {object} */
  defaults() {
    return {};
  }
  /** @param {any} _state @returns {Promise<object>} */
  async find(_state) {
    throw new Error("not written");
  }
  /** @param {string} _id @returns {Promise<object>} */
  async show(_id) {
    throw new Error("not written");
  }
  /** @param {any} _message @returns {Promise<void>} */
  async insert(_message) {
    throw new Error("not written");
  }
  /** @param {any} _message @returns {Promise<string>} */
  async copy(_message) {
    throw new Error("not written");
  }
  /** @param {any} _message what the page asked with ask() @returns {Promise<object>} */
  async answer(_message) {
    throw new Error("not written");
  }

  /**
   * Where to insert: in new cells of `editor`, or, with a `cursor`, there.
   * `undefined`, and a message, if nothing's open to insert into. A new cell
   * needs a notebook, and a Python file has only its cursor.
   * @param {"cell" | "cursor"} where
   */
  place(where) {
    const editor = this.target.notebook;
    const cursor = where === "cursor" || !editor ? this.target.cursor : undefined;
    if (!cursor && !editor) {
      vscode.window.showInformationMessage("Open a notebook or a Python file to insert it into.");
      return undefined;
    }
    return { editor, cursor, emptyCell: !!editor && !!cursor && !cursor.document.getText().trim() };
  }

  dispose() {
    this.panel?.dispose();
  }
}

/** Markdown drawn by VS Code, math and all @param {string} text @returns {Promise<string>} */
async function draw(text) {
  if (!text) return "";
  const render = (markdown) => vscode.commands.executeCommand("markdown.api.render", markdown);
  const html = /** @type {string} */ (await render(text));
  // it leaves the math in an HTML table's cells as it is: a states table's $T$ [K]
  const cells = /(<t[hd][^>]*>)([^<]*\$[^<]*)/g;
  const math = /\$[^$]+\$/g;
  const left = new Set([...html.matchAll(cells)].flatMap((m) => m[2].match(math) ?? []));
  const drawn = new Map(await Promise.all([...left].map(async (m) =>
    /** @type {[string, string]} */ ([m, String(await render(m)).replace(/^\s*<p[^>]*>|<\/p>\s*$/g, "")]))));
  return html.replace(cells, (_, tag, cell) => tag + cell.replace(math, (m) => drawn.get(m) ?? m));
}

/** @param {any} error */
function problem(error) {
  return { type: "problem", message: String(error?.message ?? error), action: error instanceof SetupError ? error.action : "retry" };
}

module.exports = { Session, View, draw };
