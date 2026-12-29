// kiloJoule's extension for JupyterLab, Jupyter Notebook 7 and JupyterLite:
// the Formulas, Snippets, Figures, Properties and Plots pages of the VS Code extension (page.js,
// formulas.js, snippets.js, figures.js, properties.js, plots.js, page.css, skeleton.js: the same files), beside
// the notebook. It asks the notebook's own kernel, over a comm that
// kilojoule.editor answers, so it shows that kernel's kiloJoule, a
// course's formulas among them, and needs nothing on the server.
//
// It also draws the footnotes in a notebook's Markdown, which JupyterLab
// hasn't (footnotes.js, the VS Code extension's too).
//
// Plain JavaScript with no build step. This file is the container
// JupyterLab loads an extension from (webpack's module federation: init()
// is given the modules JupyterLab shares, get() gives a module of ours).
var _JUPYTERLAB = typeof _JUPYTERLAB === "undefined" ? {} : _JUPYTERLAB;
(() => {
  "use strict";
  const NAME = "kilojoule";
  /** kiloJoule's own, written here when its wheel is built (setup.py); 0.0.0 in a checkout */
  const VERSION = "0.0.0";
  /** the kilojoule.editor protocol it speaks */
  const PROTOCOL = 1;
  const COMM = "kilojoule.editor";
  /** where this file is: the others are beside it */
  const BASE = new URL(".", /** @type {HTMLScriptElement} */ (document.currentScript).src).href;
  const beside = (name) => `${BASE}${name}?v=${VERSION}`;

  /** The setup cell: the lines a notebook starts with, as VS Code's views insert them */
  const SETUP = {
    snippet: 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup(${1|"heat transfer","thermo","fluids","humid air"|})$0',
    text: 'import kilojoule as kj\nfrom kilojoule.symbols import *\n\nkj.setup("heat transfer")',
  };
  /** Run in the kernel, unseen, before the comm is opened. A function, so no name is left in the notebook's */
  const LISTEN = "def _kilojoule_listen():\n    import kilojoule.editor\n    kilojoule.editor.listen()\n_kilojoule_listen()\ndel _kilojoule_listen";

  /** The marks a kernel's footnotes have: asked of kiloJoule if the notebook has imported it, and an error if not */
  const MARKS = '__import__("sys").modules["kilojoule"].params["display.note_marks"]';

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

  // ------------------------------------------------- footnotes in Markdown

  /** Draws the footnotes in the notebooks' Markdown cells, and in the Markdown their cells show */
  class Footnotes {
    constructor(tracker, rendermime, executed) {
      this.tracker = tracker;
      /** what's drawn that has a footnote: renderer -> {model: what it was given, as: what it drew} */
      this.drawn = new Map();
      this.marks = new WeakMap(); // notebook -> the kind of marks its kernel says
      this.waiting = undefined;
      this.writer = import(beside("footnotes.js")).catch((error) => console.warn("kiloJoule: no footnotes:", error));
      // (a notebook has a copy of the renderers as they are when it's opened)
      const factory = rendermime.getFactory("text/markdown");
      if (!factory) return;
      const createRenderer = (options) => this.extend(factory.createRenderer(options));
      rendermime.addFactory({ ...factory, createRenderer }, rendermime.getRank("text/markdown"));
      const watch = (panel) => {
        panel.context.model.contentChanged.connect(() => this.soon());
        panel.sessionContext.ready.then(() => this.ask(panel)).catch(() => {});
      };
      tracker.forEach(watch);
      tracker.widgetAdded.connect((_, panel) => watch(panel));
      executed.connect((_, { notebook }) => {
        const panel = tracker.find((panel) => panel.content === notebook);
        if (panel) this.ask(panel);
      });
    }

    extend(renderer) {
      const { render, onAfterAttach } = renderer;
      renderer.render = async (model) => {
        const text = model.data["text/markdown"];
        if (typeof text !== "string" || !text.includes("[^") || !(await this.writer)) {
          this.drawn.delete(renderer);
          return render.call(renderer, model);
        }
        const as = await this.write(renderer, text);
        this.drawn.set(renderer, { model, as });
        const { metadata, trusted } = model;
        return render.call(renderer, { data: { ...model.data, "text/markdown": as }, metadata, trusted, setData: () => {} });
      };
      // which notebook and cell it's in is known for sure once it's there
      renderer.onAfterAttach = (message) => {
        onAfterAttach.call(renderer, message);
        if (this.drawn.has(renderer)) this.soon(0);
      };
      return renderer;
    }

    /** The notebook a renderer is in, and the index of its cell. Before it's in the page, a Markdown cell is known by its text */
    place(renderer, text) {
      const { node } = renderer;
      const inside = node.isConnected ? this.tracker.find((panel) => panel.node.contains(node)) : undefined;
      if (inside) return { panel: inside, at: inside.content.widgets.findIndex((cell) => cell.node.contains(node)) };
      const index = (panel) => panel.content.widgets.findIndex((cell) => cell.model.type === "markdown" && cell.model.sharedModel.getSource() === text);
      const { currentWidget } = this.tracker;
      const panel = currentWidget && index(currentWidget) >= 0 ? currentWidget : this.tracker.find((panel) => index(panel) >= 0);
      return { panel, at: panel ? index(panel) : -1 };
    }

    async write(renderer, text) {
      const { draw, nearest, written } = await this.writer;
      const { panel, at } = this.place(renderer, text);
      if (!panel) return text; // an output that isn't in its cell yet, or no notebook's
      const places = panel.content.widgets.map(({ model }) => (model.type === "markdown" ? { notes: written(model.sharedModel.getSource()) } : {}));
      return draw(text, this.marks.get(panel) ?? this.saved(panel) ?? "symbols", (name) => nearest(places, at, name));
    }

    /** The kind of marks in what the notebook's cells already show, if they have footnotes */
    saved(panel) {
      for (const { model } of panel.content.widgets) {
        for (let i = 0; i < (model.outputs?.length ?? 0); i++) {
          const shown = /<small data-kilojoule-note="1"><sup>([^<]+)</.exec(String(model.outputs.get(i).data["text/markdown"] ?? ""));
          if (shown) return /^\d/.test(shown[1]) ? "numbers" : /^[a-z]/.test(shown[1]) ? "letters" : "symbols";
        }
      }
      return undefined;
    }

    /** Ask a notebook's kernel which marks it uses, if the notebook has a footnote drawn here */
    async ask(panel) {
      const kernel = panel.sessionContext.session?.kernel;
      if (!kernel || ![...this.drawn.keys()].some(({ node }) => panel.node.contains(node))) return;
      try {
        if ((await kernel.info).language_info?.name !== "python") return;
        const asked = { code: "", silent: true, store_history: false, stop_on_error: false, user_expressions: { marks: MARKS } };
        const { status, data } = (await kernel.requestExecute(asked, true).done).content.user_expressions?.marks ?? {};
        if (status !== "ok") return;
        this.marks.set(panel, data["text/plain"].replace(/['"]/g, ""));
        this.soon(0);
      } catch {
        // restarted or closed meanwhile
      }
    }

    /** Draw again what has changed, its own text or a note elsewhere, once a run of changes is over */
    soon(wait = 300) {
      if (!this.drawn.size) return;
      clearTimeout(this.waiting);
      this.waiting = setTimeout(async () => {
        for (const [renderer, { model, as }] of [...this.drawn]) {
          if (renderer.isDisposed) this.drawn.delete(renderer);
          else if ((await this.write(renderer, model.data["text/markdown"])) !== as) await renderer.renderModel(model);
        }
      }, wait);
    }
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
      this.runs = undefined; // whether this kernel's Python can start another: false in a browser (an older kiloJoule doesn't say)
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
      this.runs = hello.runs;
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
    const [{ INotebookTracker, NotebookActions }, { IRenderMimeRegistry }, apputils, { Widget }, { LabIcon, SidePanel }] =
      await Promise.all(["@jupyterlab/notebook", "@jupyterlab/rendermime", "@jupyterlab/apputils", "@lumino/widgets",
        "@jupyterlab/ui-components"].map(shared));
    const { ICommandPalette } = apputils;
    // for the Homework and Settings views, where this JupyterLab has them: choosing a file, and what's remembered
    const [filebrowser, { IDocumentManager } = {}, { IStateDB } = {}, coreutils] = await Promise.all(
      ["@jupyterlab/filebrowser", "@jupyterlab/docmanager", "@jupyterlab/statedb", "@jupyterlab/coreutils"].map((name) => shared(name).catch(() => undefined)));

    /** The notebook in use, kiloJoule answering for it, and the pages told of it */
    class Session {
      constructor(app, tracker, rendermime) {
        this.app = app;
        this.tracker = tracker;
        this.rendermime = rendermime;
        this.kilojoule = new Kilojoule();
        /** @type {any[]} */
        this.pages = [];
        /** @type {any[]} */
        this.views = []; // the lists of steps (views.js), told of the notebook as the pages are
        this.now = undefined; // what the pages were told last
        this.panel = undefined; // the notebook used last
        this.busy = Promise.resolve(); // one refresh at a time
        this.stops = undefined; // stops.js in the cells' editors, once something is inserted; null if it can't be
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
        const pages = this.pages.some((page) => page.isVisible);
        const views = this.views.filter((view) => view.isVisible);
        if (!pages && !views.length) return; // nothing shows it: the kernel is left alone
        const panel = this.tracker.currentWidget ?? undefined;
        if (panel !== this.panel) {
          this.watch(panel);
          this.now = undefined;
        }
        let problem;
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
          problem = error;
          this.now = undefined;
          this.tell({ type: "problem", message: String(error?.message ?? error), action: "retry" });
        }
        for (const view of views) await view.look(problem ? undefined : { panel }, problem);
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
        // saved, or changed since: the steps made from the file say so
        const model = panel.context.model;
        const dirty = (_, { name }) => name === "dirty" && this.views.some((view) => view.isVisible) && this.refresh();
        context.kernelChanged.connect(changed);
        context.statusChanged.connect(status);
        model.stateChanged.connect(dirty);
        this.unwatch = () => {
          context.kernelChanged.disconnect(changed);
          context.statusChanged.disconnect(status);
          model.stateChanged.disconnect(dirty);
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

      /**
       * New cells below the one selected, the first in it if it's empty; the last ready to fill in
       * @param {{snippet: string, text: string}[]} cells
       */
      async insertCells(notebook, cells) {
        for (const [i, code] of cells.entries()) {
          const cell = notebook.activeCell;
          const empty = cell && cell.model.type === "code" && !cell.model.sharedModel.getSource().trim();
          if (i || !empty) NotebookActions.insertBelow(notebook);
          if (i < cells.length - 1) notebook.activeCell.model.sharedModel.setSource(code.text);
        }
        this.show(notebook);
        const made = notebook.activeCell;
        // a cell just made, or scrolled out of sight, has its editor a moment later
        await made.ready;
        for (let i = 0; i < 40 && !made.editor && !made.isDisposed; i++) await new Promise((resolve) => setTimeout(resolve, 50));
        await this.write(made, cells.at(-1), true);
      }

      /** @param {{snippet: string, text: string}} code */
      async insertAtCursor(notebook, code) {
        this.show(notebook);
        await this.write(notebook.activeCell, code, false);
      }

      show(notebook) {
        this.app.shell.activateById(this.panel.id);
        notebook.mode = "edit";
      }

      /** stops.js for the cells' editors, made of JupyterLab's own CodeMirror; null if that can't be */
      async machinery() {
        if (this.stops === undefined) {
          try {
            const [state, view] = await Promise.all(["@codemirror/state", "@codemirror/view"].map(shared));
            // @ts-ignore
            this.stops = window.kjStops.machinery(state, view);
          } catch (error) {
            console.warn("kiloJoule: no Tab stops:", error);
            this.stops = null;
          }
        }
        return this.stops;
      }

      /**
       * Code into a cell, with its stops to Tab through; as text, where its editor can't have them
       * @param {{snippet: string, text: string}} code @param {boolean} whole in place of all the cell has, not of what's selected
       */
      async write(cell, code, whole) {
        const stops = await this.machinery();
        const editor = cell.editor;
        const view = editor?.editor; // CodeMirror's own
        try {
          if (!stops || !view?.state || !editor.injectExtension) throw new Error("not an editor of CodeMirror's");
          if (view.state.field(stops.field, false) === undefined) editor.injectExtension(stops.extension);
          stops.insert(view, code.snippet, whole ? { from: 0, to: view.state.doc.length } : undefined);
        } catch (error) {
          if (stops) console.warn("kiloJoule: inserted without Tab stops:", error);
          if (whole || !editor) cell.model.sharedModel.setSource(code.text);
          else editor.replaceSelection(code.text);
        }
        editor?.focus();
      }

      /**
       * A key pressed in a cell with stops @param {"next" | "previous" | "end"} what
       */
      key(what) {
        const dom = document.activeElement?.closest(".cm-editor");
        const view = dom && this.stops?.viewOf(dom);
        if (view) this.stops[what](view);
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
              this.told({ type: "answered", what, asked, ...told });
              break;
            }
            case "setup": {
              const place = this.session.place("cell", this);
              if (place) await this.session.insertCells(place.notebook, [SETUP]);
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
        return { comments: true, magic: true };
      }

      find(state) {
        return this.kilojoule.ask("formulas.find", state);
      }

      // (a widget has a show() of its own)
      item(id) {
        return this.kilojoule.ask("formulas.show", { id });
      }

      async insert({ where, call, magic }) {
        const place = this.session.place(where, this);
        if (!place) return;
        const code = await this.kilojoule.ask("formulas.call", { ...call, magic: magic && (!place.cursor || place.emptyCell) });
        if (place.cursor) await this.session.insertAtCursor(place.notebook, code);
        else await this.session.insertCells(place.notebook, [code]);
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
        // in among other code it's one piece, with no %%kilojoule line
        const cursor = place.cursor && !place.emptyCell;
        const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cursor, cells: this.session.cells });
        if (cursor) await this.session.insertAtCursor(place.notebook, cells[0]);
        else await this.session.insertCells(place.notebook, cells);
      }

      async copy({ id, example }) {
        const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cells: this.session.cells });
        return cells.map((cell) => cell.text).join("\n\n");
      }
    }

    class Figures extends Page {
      find(state) {
        return this.kilojoule.ask("figures.find", state);
      }

      item(id) {
        return this.kilojoule.ask("figures.show", { id });
      }

      async insert({ where, id }) {
        const place = this.session.place(where, this);
        if (!place) return;
        // among other code it's the part alone, for the figure being drawn there
        const whole = !place.cursor || place.emptyCell;
        const { cells } = await this.kilojoule.ask("figures.insert", { id, whole, cells: this.session.cells });
        if (whole) await this.session.insertCells(place.notebook, cells);
        else await this.session.insertAtCursor(place.notebook, cells[0]);
      }

      async copy({ id }) {
        const { cells } = await this.kilojoule.ask("figures.insert", { id, whole: false, cells: this.session.cells });
        return cells[0].text;
      }
    }

    class Properties extends Page {
      defaults() {
        return { magic: true };
      }

      find(state) {
        return this.kilojoule.ask("properties.find", state);
      }

      item(id) {
        return this.kilojoule.ask("properties.show", { id });
      }

      /** What the page asks besides: a state looked up */
      answer({ what, id, model, given }) {
        if (what !== "state") throw new Error(`The Properties view has no ${what}.`);
        return this.kilojoule.ask("properties.state", { id, model, given });
      }

      async insert({ where, ...call }) {
        const place = this.session.place(where, this);
        if (!place) return;
        // among other code a lookup is its lines alone, with no %%kilojoule line
        const whole = !place.cursor || place.emptyCell;
        const code = await this.code({ ...call, magic: call.magic && whole });
        if (place.cursor) await this.session.insertAtCursor(place.notebook, code);
        else await this.session.insertCells(place.notebook, [code]);
      }

      async copy(call) {
        return (await this.code({ ...call, magic: false })).text;
      }

      code({ id, model, what, given, find, magic }) {
        return this.kilojoule.ask("properties.code", { id, model, what, given, find, magic: what === "lookup" && magic, cells: this.session.cells });
      }
    }

    class Plots extends Page {
      find(state) {
        return this.kilojoule.ask("plots.find", state);
      }

      item(id) {
        return this.kilojoule.ask("plots.show", { id });
      }

      /** What the page asks besides: the plot drawn from what's typed (with the notebook's states, which this kernel has) */
      answer({ what, id, values }) {
        if (what !== "draw") throw new Error(`The Plots view has no ${what}.`);
        return this.kilojoule.ask("plots.draw", { id, values });
      }

      async insert({ where, id, values, example }) {
        const place = this.session.place(where, this);
        if (!place) return;
        // in among other code it's one piece
        const cursor = place.cursor && !place.emptyCell;
        const { cells } = await this.kilojoule.ask("plots.code", { id, values, example, cursor, cells: this.session.cells });
        if (cursor) await this.session.insertAtCursor(place.notebook, cells[0]);
        else await this.session.insertCells(place.notebook, cells);
      }

      async copy({ id, values, example }) {
        const { cells } = await this.kilojoule.ask("plots.code", { id, values, example, cells: this.session.cells });
        return cells.map((cell) => cell.text).join("\n\n");
      }
    }

    const plugin = {
      id: "kilojoule:plugin",
      description: "kiloJoule's formulas, snippets and figure parts, beside the notebook",
      autoStart: true,
      requires: [INotebookTracker, IRenderMimeRegistry],
      optional: [ICommandPalette, IDocumentManager, IStateDB].filter(Boolean),
      activate: async (app, tracker, rendermime, ...optional) => {
        const footnotes = new Footnotes(tracker, rendermime, NotebookActions.executed); // first: before a notebook is opened
        // (a token JupyterLab doesn't share isn't asked for, so what's given is counted from the ones that are)
        const [palette, documents, kept] = [ICommandPalette, IDocumentManager, IStateDB].map((token) => (token ? optional.shift() : undefined));
        const [svgstr] = await Promise.all([text("kj.svg"), styles(), script("skeleton.js"), script("page.js"), script("stops.js"),
          script("groups.js"), script("views.js")]);
        const session = new Session(app, tracker, rendermime);
        const panel = new SidePanel();
        panel.id = "kilojoule-panel";
        panel.title.icon = new LabIcon({ name: "kilojoule:icon", svgstr });
        panel.title.caption = "kiloJoule";
        // @ts-ignore
        const { PAGES } = window.kjSkeleton;
        const kinds = [[Formulas, PAGES.formulas], [Snippets, PAGES.snippets], [Figures, PAGES.figures], [Properties, PAGES.properties],
          [Plots, PAGES.plots]];
        const labels = { formulas: "Find a Formula", snippets: "Find a Snippet", figures: "Find a Figure Part",
          properties: "Find a Substance's Properties", plots: "Find a Plot" };
        /** Open the side bar on one view, with the room the others had: a click on a heading opens another beside it */
        const alone = (index) => {
          app.shell.activateById(panel.id);
          panel.content.widgets.forEach((_, other) => (other === index ? panel.content.expand(other) : panel.content.collapse(other)));
        };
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
            label: labels[page.id],
            caption: `Open kiloJoule's ${page.title.toLowerCase()}, beside the notebook`,
            execute: () => {
              alone(index);
              made.host.find("words")?.focus();
            },
          });
          palette?.addItem({ command, category: "kiloJoule" });
        }
        // Tab from one stop of what was inserted to the next. The editor takes these keys itself (stops.js),
        // where JupyterLab gives it a key first: 4.1 and later, and Jupyter Notebook 7.1 and later. These
        // bindings are for one that looks at its own bindings first. Bound for an editor with stops alone, they
        // come ahead of its Tab (complete), Shift+Tab (help) and Escape (leave the cell).
        const keys = [["next", "Tab", "Go to the Next Tab Stop"], ["previous", "Shift Tab", "Go to the Previous Tab Stop"],
          ["end", "Escape", "Leave the Tab Stops"]];
        for (const [what, key, label] of keys) {
          const command = `kilojoule:${what}-stop`;
          app.commands.addCommand(command, { label, execute: () => session.key(what) });
          app.commands.addKeyBinding({ command, keys: [key], selector: ":not(.jp-mod-completer-active) > .kj-stops" });
        }
        // the lists of steps: what to do with the notebook, and what its settings files give it
        // @ts-ignore
        const { Homework, Settings } = window.kjViews({ Widget, apputils, filebrowser, coreutils, session, SetupError, setup: SETUP, documents, kept });
        for (const [index, [Kind, label]] of [[Homework, "Show the Homework Steps"], [Settings, "Show the Settings Files"]].entries()) {
          const made = new Kind();
          panel.addWidget(made);
          const command = `kilojoule:${made.id.replace("kilojoule-", "")}`;
          app.commands.addCommand(command, {
            label,
            caption: `Open kiloJoule's ${made.title.label.toLowerCase()} view, beside the notebook`,
            execute: () => alone(kinds.length + index),
          });
          palette?.addItem({ command, category: "kiloJoule" });
        }
        // a file saved or made may be a settings file, or what a step waits for
        let soon;
        app.serviceManager.contents.fileChanged.connect(() => {
          clearTimeout(soon);
          soon = setTimeout(() => session.views.some((view) => view.isVisible) && session.refresh(), 500);
        });
        for (let index = 1; index < kinds.length + 2; index++) panel.content.collapse(index); // the formulas have the room until another is asked for
        app.shell.add(panel, "right", { rank: 900, type: "kiloJoule" });
        // for a test to see, and to ask through
        // @ts-ignore
        window.kjLab = { version: VERSION, session, footnotes };
      },
    };
    return [plugin];
  }
})();
