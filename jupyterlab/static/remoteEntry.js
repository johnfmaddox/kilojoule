// kiloJoule's extension for JupyterLab, Jupyter Notebook 7 and JupyterLite:
// the Formulas and Snippets pages of the VS Code extension (page.js,
// formulas.js, snippets.js, page.css, skeleton.js: the same files), beside
// the notebook. It asks the notebook's own kernel, over a comm that
// kilojoule.editor answers, so it shows that kernel's kiloJoule, a
// course's formulas among them, and needs nothing on the server.
//
// Plain JavaScript with no build step. This file is the container
// JupyterLab loads an extension from (webpack's module federation: init()
// is given the modules JupyterLab shares, get() gives a module of ours).
var _JUPYTERLAB = typeof _JUPYTERLAB === "undefined" ? {} : _JUPYTERLAB;
(() => {
  "use strict";
  const NAME = "kilojoule";
  const VERSION = "0.1.0";
  /** the kilojoule.editor protocol it speaks */
  const PROTOCOL = 1;
  const COMM = "kilojoule.editor";
  /** where this file is: the others are beside it */
  const BASE = new URL(".", /** @type {HTMLScriptElement} */ (document.currentScript).src).href;
  const beside = (name) => `${BASE}${name}?v=${VERSION}`;

  /** The setup cell: the course notebooks' header */
  const SETUP = 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup("heat transfer")';
  /** Run in the kernel, unseen, before the comm is opened. A function, so no name is left in the notebook's */
  const LISTEN = "def _kilojoule_listen():\n    import kilojoule.editor\n    kilojoule.editor.listen()\n_kilojoule_listen()\ndel _kilojoule_listen";

  // ---------------------------------------------------- JupyterLab's modules

  let scope; // what JupyterLab shares: name -> version -> {get, loaded}

  /** A module JupyterLab shares: the copy it uses itself, so its tokens are JupyterLab's */
  async function shared(name) {
    const versions = Object.entries(scope?.[name] ?? {});
    if (!versions.length) throw new Error(`kiloJoule: this JupyterLab doesn't share ${name}`);
    const parts = (v) => v.split(/[.-]/).map((n) => parseInt(n, 10) || 0);
    const newer = ([a], [b]) => {
      const [x, y] = [parts(a), parts(b)];
      for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return (x[i] ?? 0) - (y[i] ?? 0);
      return 0;
    };
    const [, entry] = versions.find(([, e]) => e.loaded) ?? versions.sort(newer).at(-1);
    entry.loaded = 1;
    return (await entry.get())();
  }

  _JUPYTERLAB[NAME] = {
    init(shareScope) {
      scope = shareScope;
    },
    async get(module) {
      if (module !== "./extension") throw new Error(`Module "${module}" does not exist in container.`);
      const exported = { __esModule: true, default: await extension() };
      return () => exported;
    },
  };

  // --------------------------------------------------------------- loading

  /** Run a script beside this one */
  function script(name) {
    return new Promise((resolve, reject) => {
      const made = document.createElement("script");
      made.src = beside(name);
      made.onload = () => resolve(undefined);
      made.onerror = () => reject(new Error(`kiloJoule: ${name} didn't load`));
      document.head.append(made);
    });
  }

  async function text(name) {
    const got = await fetch(beside(name));
    if (!got.ok) throw new Error(`kiloJoule: ${name} didn't load`);
    return got.text();
  }

  /** page.css for a page that isn't a document of its own */
  async function styles() {
    const [page, lab] = await Promise.all([text("page.css"), text("lab.css")]);
    const made = document.createElement("style");
    made.id = "kilojoule-styles";
    made.textContent = `.kj-page {\n${page.replaceAll("@media", "@container kj-page")}\n}\n${lab}`;
    document.head.append(made);
  }

  // ------------------------------------------------------------ the kernel

  /** Something to fix before the pages can show anything */
  class SetupError extends Error {}

  /** kiloJoule in a notebook's kernel */
  class Kilojoule {
    constructor() {
      this.kernel = undefined;
      this.comm = undefined;
      this.version = "";
      this.waiting = new Map();
      this.last = 0;
    }

    /** Answer from this kernel; true if it's another than before, or was restarted */
    async use(kernel) {
      if (kernel === this.kernel && this.comm && !this.comm.isDisposed) return false;
      this.stop();
      const language = (await kernel.info).language_info?.name;
      if (language !== "python") throw new SetupError(`kiloJoule works in Python notebooks. This one's kernel runs ${language ?? "something else"}.`);
      const reply = await kernel.requestExecute({ code: LISTEN, silent: true, store_history: false, stop_on_error: false }, true).done;
      const { status, ename, evalue } = /** @type {any} */ (reply.content);
      if (status !== "ok") {
        if (ename === "ModuleNotFoundError" && /'kilojoule'/.test(evalue))
          throw new SetupError("kiloJoule isn't installed in this notebook's kernel. In a cell: %pip install kilojoule");
        if (ename === "ModuleNotFoundError" || ename === "AttributeError")
          throw new SetupError("This notebook's kiloJoule is older than these views need: 0.7 or later.");
        throw new SetupError(`kiloJoule didn't start in this notebook's kernel: ${ename}: ${evalue}`);
      }
      const comm = kernel.createComm(COMM);
      comm.onMsg = (message) => {
        const { id, result, error } = /** @type {any} */ (message.content.data);
        const asked = this.waiting.get(id);
        this.waiting.delete(id);
        if (error === undefined) asked?.resolve(result);
        else asked?.reject(new Error(error));
      };
      comm.onClose = () => this.kernel === kernel && this.stop();
      await comm.open().done;
      this.kernel = kernel;
      this.comm = comm;
      const hello = await this.ask("hello");
      if (hello.protocol !== PROTOCOL) {
        this.stop();
        throw new SetupError(`This notebook's kiloJoule (${hello.version}) and these views don't match. Update the older of the two.`);
      }
      this.version = hello.version;
      return true;
    }

    /** @param {string} method @param {object} [params] @returns {Promise<any>} */
    ask(method, params = {}) {
      const comm = this.comm;
      if (!comm || comm.isDisposed) return Promise.reject(new SetupError("The notebook's kernel isn't running."));
      const id = ++this.last;
      return new Promise((resolve, reject) => {
        this.waiting.set(id, { resolve, reject });
        comm.send({ id, method, params });
      });
    }

    stop() {
      const comm = this.comm;
      this.kernel = this.comm = undefined;
      for (const asked of this.waiting.values()) asked.reject(new SetupError("The notebook's kernel stopped."));
      this.waiting.clear();
      try {
        if (comm && !comm.isDisposed) comm.close();
      } catch {
        // its kernel is gone
      }
    }
  }

  // ---------------------------------------------------------- the extension

  async function extension() {
    const [{ INotebookTracker, NotebookActions }, { IRenderMimeRegistry }, { ICommandPalette }, { Widget }, { LabIcon, SidePanel }] =
      await Promise.all(["@jupyterlab/notebook", "@jupyterlab/rendermime", "@jupyterlab/apputils", "@lumino/widgets",
        "@jupyterlab/ui-components"].map(shared));

    /** The notebook in use, kiloJoule answering for it, and the pages told of it */
    class Session {
      constructor(app, tracker, rendermime) {
        this.app = app;
        this.tracker = tracker;
        this.rendermime = rendermime;
        this.kilojoule = new Kilojoule();
        /** @type {any[]} */
        this.pages = [];
        this.now = undefined; // what the pages were told last
        this.panel = undefined; // the notebook used last
        this.busy = Promise.resolve(); // one refresh at a time
        tracker.currentChanged.connect(() => this.refresh());
        // a cell that ran may have been the setup cell, or one that changes it
        NotebookActions.executed.connect((_, { notebook }) => notebook === this.panel?.content && this.refresh());
      }

      tell(message) {
        for (const page of this.pages) page.told(message);
      }

      /** The text of the notebook's code cells */
      get cells() {
        return (this.panel?.content.widgets ?? []).filter((cell) => cell.model.type === "code")
          .map((cell) => cell.model.sharedModel.getSource());
      }

      /** Answer for the notebook in use @param {{again?: boolean}} [how] again: tell the pages even if nothing changed */
      refresh(how = {}) {
        this.busy = this.busy.then(() => this.refreshNow(how)).catch((error) => console.warn("kiloJoule:", error));
        return this.busy;
      }

      async refreshNow({ again = false }) {
        if (!this.pages.some((page) => page.isVisible)) return; // nothing shows it: the kernel is left alone
        const panel = this.tracker.currentWidget ?? undefined;
        if (panel !== this.panel) {
          this.watch(panel);
          this.now = undefined;
        }
        try {
          if (!panel) throw new SetupError("Open a notebook to see what its kiloJoule has.");
          if (!this.now) this.tell({ type: "starting" });
          await panel.sessionContext.ready;
          const kernel = panel.sessionContext.session?.kernel;
          if (!kernel) throw new SetupError("This notebook has no kernel. Choose one, then try again.");
          const other = await this.kilojoule.use(kernel);
          const context = await this.kilojoule.ask("context", { cells: this.cells });
          const about = { type: "context", version: this.kilojoule.version, messages: context.messages, needsSetup: !context.imported };
          const changed = again || other || context.changed || JSON.stringify(about) !== JSON.stringify(this.now);
          this.now = about;
          if (changed) this.tell(about);
        } catch (error) {
          this.now = undefined;
          this.tell({ type: "problem", message: String(error?.message ?? error), action: "retry" });
        }
      }

      /** Follow this notebook's kernel: another one, or the same restarted */
      watch(panel) {
        this.unwatch?.();
        this.panel = panel;
        if (!panel) return;
        const context = panel.sessionContext;
        const changed = () => {
          this.kilojoule.stop();
          this.now = undefined;
          this.refresh();
        };
        const status = (_, now) => (now === "restarting" || now === "autorestarting") && changed();
        context.kernelChanged.connect(changed);
        context.statusChanged.connect(status);
        this.unwatch = () => {
          context.kernelChanged.disconnect(changed);
          context.statusChanged.disconnect(status);
        };
      }

      restart() {
        this.kilojoule.stop();
        this.now = undefined;
        return this.refresh({ again: true });
      }

      // ------------------------------------------------- into the notebook

      /**
       * Where to insert: undefined, and a message, without a notebook
       * @param {"cell" | "cursor"} where @param {any} page
       */
      place(where, page) {
        const notebook = this.panel?.content;
        if (!notebook || this.panel.isDisposed) {
          page.told({ type: "failed", message: "Open a notebook to insert it into." });
          return undefined;
        }
        const cell = notebook.activeCell;
        const empty = !!cell && cell.model.type === "code" && !cell.model.sharedModel.getSource().trim();
        return { notebook, cursor: where === "cursor" && !!cell?.editor, emptyCell: empty };
      }

      /** New cells below the one selected, the first in it if it's empty @param {string[]} texts */
      insertCells(notebook, texts) {
        texts.forEach((text, i) => {
          const cell = notebook.activeCell;
          const empty = cell && cell.model.type === "code" && !cell.model.sharedModel.getSource().trim();
          if (i || !empty) NotebookActions.insertBelow(notebook);
          notebook.activeCell.model.sharedModel.setSource(text);
        });
        this.show(notebook);
      }

      insertAtCursor(notebook, text) {
        notebook.activeCell.editor.replaceSelection(text);
        this.show(notebook);
      }

      show(notebook) {
        this.app.shell.activateById(this.panel.id);
        notebook.mode = "edit";
      }
    }

    /** A page of what kiloJoule has to search, read and insert: the host of page.js */
    class Page extends Widget {
      /** @param {Session} session @param {any} page one of skeleton.js's PAGES */
      constructor(session, page) {
        super();
        this.session = session;
        this.kilojoule = session.kilojoule;
        this.page = page;
        this.id = `kilojoule-${page.id}`;
        this.title.label = page.title;
        this.addClass("kj-page");
        // @ts-ignore
        this.node.innerHTML = window.kjSkeleton.body(page);
        this.kept = undefined;
        this.listener = undefined;
        session.pages.push(this);
      }

      /** What page.js asks of where it is */
      get host() {
        return {
          find: (id) => this.node.querySelector(`#${CSS.escape(id)}`),
          post: (message) => this.receive(message),
          listen: (f) => (this.listener = f),
          getState: () => this.kept,
          setState: (state) => (this.kept = { ...state }),
          draw: (element, markdown) => this.draw(element, markdown),
          width: () => this.node.clientWidth,
        };
      }

      told(message) {
        this.listener?.(message);
      }

      /** kiloJoule's Markdown, math and all, as a notebook's Markdown cell is drawn */
      draw(element, markdown) {
        if (!markdown) return;
        const rendermime = this.session.rendermime;
        const renderer = rendermime.createRenderer("text/markdown");
        element.append(renderer.node);
        renderer.renderModel(rendermime.createModel({ data: { "text/markdown": markdown } }))
          // the renderer draws math only as a widget put in place; its element was, with no word to it
          .then(() => rendermime.latexTypesetter?.typeset(renderer.node))
          .catch((error) => (renderer.node.textContent = String(error)));
      }

      onAfterShow() {
        this.session.refresh();
      }

      async receive(message) {
        try {
          switch (message.type) {
            case "ready":
              this.told({ type: "defaults", ...this.defaults() });
              await this.session.refresh({ again: true });
              break;
            case "find":
              this.told({ type: "found", asked: message.asked, ...(await this.find(message.state)) });
              break;
            case "show":
              this.told({ type: "shown", asked: message.asked, item: await this.item(message.id) });
              break;
            case "insert":
              await this.insert(message);
              break;
            case "copy":
              await navigator.clipboard.writeText(await this.copy(message));
              this.told({ type: "copied", button: message.button ?? "copy" });
              break;
            case "open":
              if (/^https?:/.test(message.href)) window.open(message.href, "_blank", "noopener");
              break;
            case "setup": {
              const place = this.session.place("cell", this);
              if (place) this.session.insertCells(place.notebook, [SETUP]);
              break;
            }
            case "retry":
              await this.session.restart();
              break;
          }
        } catch (error) {
          if (error instanceof SetupError) {
            this.session.now = undefined;
            this.session.tell({ type: "problem", message: error.message, action: "retry" });
          } else {
            console.warn(`kiloJoule: ${message.type}:`, error);
            this.told({ type: "failed", message: String(error?.message ?? error) });
          }
        }
      }

      // each page's own
      defaults() {
        return {};
      }
    }

    class Formulas extends Page {
      defaults() {
        return { comments: true, showcalc: true };
      }

      find(state) {
        return this.kilojoule.ask("formulas.find", state);
      }

      // (a widget has a show() of its own)
      item(id) {
        return this.kilojoule.ask("formulas.show", { id });
      }

      async insert({ where, call, showcalc }) {
        const place = this.session.place(where, this);
        if (!place) return;
        const code = await this.kilojoule.ask("formulas.call", { ...call, showcalc: showcalc && (!place.cursor || place.emptyCell) });
        if (place.cursor) this.session.insertAtCursor(place.notebook, code.text);
        else this.session.insertCells(place.notebook, [code.text]);
      }

      async copy({ call, button }) {
        if (button !== "python") return (await this.kilojoule.ask("formulas.call", call)).text;
        const { id, target, options } = call;
        return (await this.kilojoule.ask("formulas.python", { id, target, options })).text;
      }
    }

    class Snippets extends Page {
      find(state) {
        return this.kilojoule.ask("snippets.find", state);
      }

      item(id) {
        return this.kilojoule.ask("snippets.show", { id });
      }

      async insert({ where, id, example }) {
        const place = this.session.place(where, this);
        if (!place) return;
        // in among other code it's one piece, with no %%showcalc line
        const cursor = place.cursor && !place.emptyCell;
        const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cursor, cells: this.session.cells });
        if (cursor) this.session.insertAtCursor(place.notebook, cells[0].text);
        else this.session.insertCells(place.notebook, cells.map((cell) => cell.text));
      }

      async copy({ id, example }) {
        const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cells: this.session.cells });
        return cells.map((cell) => cell.text).join("\n\n");
      }
    }

    const plugin = {
      id: "kilojoule:plugin",
      description: "kiloJoule's formulas and snippets, beside the notebook",
      autoStart: true,
      requires: [INotebookTracker, IRenderMimeRegistry],
      optional: [ICommandPalette],
      activate: async (app, tracker, rendermime, palette) => {
        const [svgstr] = await Promise.all([text("kj.svg"), styles(), script("skeleton.js"), script("page.js")]);
        const session = new Session(app, tracker, rendermime);
        const panel = new SidePanel();
        panel.id = "kilojoule-panel";
        panel.title.icon = new LabIcon({ name: "kilojoule:icon", svgstr });
        panel.title.caption = "kiloJoule";
        // @ts-ignore
        const { PAGES } = window.kjSkeleton;
        const kinds = [[Formulas, PAGES.formulas], [Snippets, PAGES.snippets]];
        for (const [index, [Kind, page]] of kinds.entries()) {
          const made = new Kind(session, page);
          panel.addWidget(made);
          // the page's script starts it in the host named while it runs
          // @ts-ignore
          window.kjHost = made.host;
          try {
            await script(`${page.id}.js`);
          } finally {
            // @ts-ignore
            delete window.kjHost;
          }
          const command = `kilojoule:${page.id}`;
          app.commands.addCommand(command, {
            label: page.id === "formulas" ? "Find a Formula" : "Find a Snippet",
            caption: `Open kiloJoule's ${page.title.toLowerCase()}, beside the notebook`,
            execute: () => {
              app.shell.activateById(panel.id);
              panel.content.expand(index);
              made.host.find("words")?.focus();
            },
          });
          palette?.addItem({ command, category: "kiloJoule" });
        }
        panel.content.collapse(1); // the formulas have the room until the snippets are asked for
        app.shell.add(panel, "right", { rank: 900, type: "kiloJoule" });
        // for a test to see, and to ask through
        // @ts-ignore
        window.kjLab = { version: VERSION, session };
      },
    };
    return [plugin];
  }
})();
