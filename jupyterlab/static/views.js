// The Homework and Settings views in JupyterLab: the lists the VS Code
// extension shows (vscode/media/groups.js says what's in them, for both),
// drawn here and done here. The notebook's kernel says how things stand,
// and a step that runs, such as checking a notebook, is a command line the
// kernel starts beside itself and reads back (kilojoule.editor's `run`), so
// there's nothing for the Jupyter server to have.
//
// The kernel's files and JupyterLab's are the same ones by two names: the
// kernel's are paths on its computer, JupyterLab's are counted from the
// folder it shows. `Place` turns one into the other.
(function () {
  "use strict";

  /** @param {string} tag @param {Record<string, any>} [set] @param {(Node | string)[]} [inside] */
  function make(tag, set = {}, inside = []) {
    const made = document.createElement(tag);
    for (const [name, value] of Object.entries(set)) {
      if (value === undefined || value === false) continue;
      if (name === "class") made.className = value;
      else if (name === "text") made.textContent = value;
      else made.setAttribute(name, value === true ? "" : value);
    }
    made.append(...inside);
    return made;
  }

  /** Markdown's marks taken off, for a tooltip of plain text @param {string} [text] */
  const plain = (text) => text?.replace(/\\([\\`*_{}[\]()#+.!|<>-])|[`*]/g, "$1");

  const slashed = (file) => file.replaceAll("\\", "/").replace(/\/+$/, "");

  /** Where the notebook is, by the kernel's name for it and by JupyterLab's */
  class Place {
    /** @param {{path: string, folder: string, root: string | null}} told kilojoule.editor's notebook.place */
    constructor({ path, folder, root }) {
      this.path = path;
      this.folder = folder;
      this.root = root === null ? null : slashed(root);
      // Windows's names are the same in either case
      this.same = /^[A-Za-z]:/.test(path) ? (a, b) => a.toLowerCase() === b.toLowerCase() : (a, b) => a === b;
    }

    /** JupyterLab's name for a file of the kernel's; undefined if it's outside the folder JupyterLab shows */
    served(file) {
      if (this.root === null) return undefined;
      const name = slashed(file);
      if (this.same(name, this.root)) return "";
      const under = `${this.root}/`.replace(/\/+$/, "/");
      return this.same(name.slice(0, under.length), under) ? name.slice(under.length) : undefined;
    }

    /** The kernel's name for a file of JupyterLab's */
    local(served) {
      if (this.root === null) throw new Error("The notebook isn't in the folder JupyterLab shows.");
      return `${this.root}/${served}`.replace(/\/{2,}/g, "/");
    }
  }

  /**
   * @param {{Widget: any, apputils: any, filebrowser?: any, coreutils?: any, session: any, SetupError: any, setup: object,
   *          documents?: any, kept?: any}} with JupyterLab's modules; the extension's session, its error for
   *   what needs fixing first, and its setup cell; JupyterLab's document manager and state database, if it has them
   */
  // @ts-ignore
  window.kjViews = ({ Widget, apputils, filebrowser, coreutils, session, SetupError, setup, documents, kept }) => {
    // @ts-ignore
    const groups = window.kjGroups;
    const { app, kilojoule } = session;
    const memory = new Map(); // what's remembered where JupyterLab has no state database

    const remember = (key, value) => (kept ? kept.save(`kilojoule:${key}`, value) : memory.set(key, value));
    const forget = (key) => (kept ? kept.remove(`kilojoule:${key}`) : memory.delete(key));
    const recall = async (key) => (kept ? kept.fetch(`kilojoule:${key}`) : memory.get(key));

    /** Ask before doing something @param {{message: string, yes: string}} what */
    async function agreed({ message, yes }) {
      const { Dialog, showDialog } = apputils;
      const answer = await showDialog({ title: "kiloJoule", body: message, buttons: [Dialog.cancelButton(), Dialog.warnButton({ label: yes })] });
      return answer.button.accept;
    }

    /** A list of steps in groups, each with how it stands; a click does one */
    class Steps extends Widget {
      /** @param {{id: string, title: string}} view */
      constructor({ id, title }) {
        super();
        this.id = `kilojoule-${id}`;
        this.title.label = title;
        this.addClass("kj-page");
        this.addClass("kj-steps");
        /** @type {any[]} */
        this.groups = [];
        /** @type {Place | undefined} */
        this.place = undefined;
        this.running = undefined; // a step's key
        this.failed = new Map(); // the keys of steps that didn't finish: why
        this.batch = false;
        this.troubled = false; // the message shown is of what's in the way of the list
        this.said = make("div", { class: "kj-said", hidden: true });
        this.list = make("div", { class: "kj-groups" });
        this.log = make("div", { class: "kj-log", hidden: true });
        this.node.append(this.said, this.list, this.log);
        session.views.push(this);
      }

      onAfterShow() {
        session.refresh();
      }

      /**
       * Look again at how things stand. The session calls it, one view at a time, with the notebook in use
       * and its kernel answering, or with what's in the way
       * @param {{panel: any} | undefined} connected @param {Error} [problem]
       */
      async look(connected, problem) {
        try {
          if (problem) throw problem;
          this.groups = await this.read(connected);
          if (this.troubled) this.say(""); // what a step said stays until the next one
          this.troubled = false;
        } catch (error) {
          if (!(error instanceof SetupError)) console.warn(`kiloJoule: ${this.id}:`, error);
          this.groups = [];
          this.say(String(error?.message ?? error), "Try again", () => session.restart());
          this.troubled = true;
        }
        this.draw();
      }

      /** How things stand: the groups @param {{panel: any}} connected @returns {Promise<any[]>} */
      async read(connected) {
        return [];
      }

      /** Where the notebook is @param {any} panel */
      async locate(panel) {
        this.place = new Place(await kilojoule.ask("notebook.place", { path: panel.context.localPath }));
        return this.place;
      }

      // ----------------------------------------------------------- drawing

      /** A message above the list, with a button if there's something to do about it */
      say(message, button = "", act = () => {}) {
        this.said.hidden = !message;
        this.said.replaceChildren(make("p", { text: message }));
        if (!button) return;
        const made = make("button", { class: "secondary", type: "button", text: button });
        made.addEventListener("click", act);
        this.said.append(made);
      }

      draw() {
        this.list.replaceChildren(...this.groups.map((group) => {
          const all = make("button", { class: "quiet", type: "button", text: "Run all", title: "Run this group's steps that aren't done, in order" });
          all.addEventListener("click", () => this.runAll(group));
          return make("section", { class: "kj-group", "data-group": group.id }, [
            make("header", { title: group.tooltip }, [
              make("span", { class: "kj-label", text: group.label }), make("span", { class: "kj-note", text: group.note ?? "" }),
              ...(group.steps.some((step) => step.run) ? [all] : []),
            ]),
            make("ul", {}, group.steps.map((step) => this.row(step))),
          ]);
        }));
      }

      row(step) {
        const key = this.key(step);
        const running = this.running === key;
        const failed = this.failed.get(key);
        const state = running ? "running" : failed ? "problem" : step.state ?? "act";
        const note = running ? "running" : failed ?? step.note ?? "";
        const main = make("button", { class: "kj-step", type: "button", title: plain(step.tooltip), "aria-label": [step.label, note || step.state].filter(Boolean).join(", ") }, [
          make("span", { class: "kj-state", "aria-hidden": "true" }), make("span", { class: "kj-label", text: step.label }),
          make("span", { class: "kj-note", text: note }),
        ]);
        main.addEventListener("click", () => this.run(step));
        const row = make("li", { "data-step": step.id, "data-state": state }, [main]);
        if (step.clear) {
          const clear = make("button", { class: "quiet kj-clear", type: "button", text: "×", title: "Take it out", "aria-label": `Take out: ${step.label}` });
          clear.addEventListener("click", () => this.clear(step));
          row.append(clear);
        }
        return row;
      }

      /** What a step that runs wrote, under the list (a widget has a show() of its own, and an update()) */
      wrote(step, state) {
        if (!this.out) {
          const hide = make("button", { class: "quiet", type: "button", text: "×", title: "Hide", "aria-label": "Hide what it wrote" });
          hide.addEventListener("click", () => (this.log.hidden = true));
          this.stopper = make("button", { class: "quiet", type: "button", text: "Stop" });
          this.heading = make("span", { class: "kj-label" });
          this.out = make("pre", { tabindex: "0" });
          this.log.append(make("header", {}, [this.heading, this.stopper, hide]), this.out);
        }
        this.log.hidden = false;
        this.heading.textContent = `${step.label}: ${state}`;
        this.stopper.hidden = state !== "running";
      }

      // ----------------------------------------------------------- the steps

      /** @param {string} id */
      step(id) {
        return this.groups.flatMap((g) => g.steps).find((s) => s.id === id);
      }

      /** A step's key: another notebook's step of the same id is another */
      key(step) {
        return `${this.groupOf(step)?.id}/${step.id}`;
      }

      groupOf(step) {
        return this.groups.find((g) => g.steps.some((s) => s.id === step.id));
      }

      /** What a group's steps are made from has changed: how they failed no longer matters */
      forget(step) {
        for (const s of this.groupOf(step)?.steps ?? []) this.failed.delete(this.key(s));
      }

      /** Run a step, or do what clicking it does; true if it finished */
      async run(step) {
        if (step.act) {
          this.say("");
          try {
            await this.act(step.act);
          } catch (error) {
            this.say(String(error?.message ?? error));
            return false;
          }
          if (step.input) this.forget(step);
          await session.refresh();
          return true;
        }
        if (!step.run || this.busy()) return false;
        return this.execute(step);
      }

      busy() {
        if (!session.views.some((view) => view.running || view.batch)) return false;
        this.say("A step is running. Wait for it to finish, or stop it.");
        return true;
      }

      async execute(step) {
        const key = this.key(step);
        this.running = key;
        this.failed.delete(key);
        this.say("");
        this.draw();
        let code;
        try {
          code = await this.command(step);
          if (code === undefined) return false; // the user decided not to
          if (code !== 0) this.failed.set(key, code === null ? "stopped before it finished" : "didn't finish: see below");
        } catch (error) {
          this.failed.set(key, "couldn't start");
          this.say(`${step.label}: ${error?.message ?? error}`);
        } finally {
          this.running = undefined;
          await session.refresh();
        }
        return code === 0;
      }

      /** Run a step's command line beside the kernel; its exit code, null if it was stopped, undefined if it never ran */
      async command(step) {
        const { run } = step;
        if (run.confirm && !(await agreed(run.confirm))) return undefined;
        const panel = session.panel;
        if (run.save === "notebook") {
          if (panel?.context.model.dirty) await panel.context.save();
        } else if (app.commands.hasCommand("docmanager:save-all")) await app.commands.execute("docmanager:save-all");
        else if (panel?.context.model.dirty) await panel.context.save();
        const { id } = await kilojoule.ask("run", { module: run.module, args: run.args, cwd: run.cwd });
        this.wrote(step, "running");
        this.out.textContent = "";
        this.stopper.onclick = () => kilojoule.ask("run.stop", { id }).catch(() => {});
        for (;;) {
          await new Promise((resolve) => setTimeout(resolve, 300));
          const { text, done, code } = await kilojoule.ask("run.read", { id });
          if (text) {
            this.out.append(text);
            this.out.scrollTop = this.out.scrollHeight;
          }
          if (done) {
            this.wrote(step, code === 0 ? "finished" : code === null ? "stopped" : "didn't finish");
            return code;
          }
        }
      }

      /** Run a group's steps that aren't done, in order, until one doesn't finish */
      async runAll(group) {
        if (this.busy()) return;
        this.batch = true;
        try {
          const did = new Set();
          // twice through: what a step brings can put an earlier one out of date
          for (const first of [true, false]) {
            for (const { id } of group.steps) {
              const step = this.step(id);
              if (!step?.run || !this.due(step, first) || (did.has(id) && step.state !== "stale")) continue;
              const steps = this.groups.find((g) => g.id === group.id)?.steps ?? [];
              if (steps.some((s) => s !== step && s.covers?.includes(id) && this.due(s, first))) continue;
              did.add(id);
              if (!(await this.execute(step))) return;
            }
          }
          if (!did.size) this.say(`${group.label}: everything's done.`);
        } finally {
          this.batch = false;
        }
      }

      due(step, first) {
        return this.failed.has(this.key(step)) || (first && !!step.always) || step.state === "stale" || step.state === "todo";
      }

      async clear(step) {
        await this.act(step.clear);
        this.forget(step);
        await session.refresh();
      }

      /** Do what a step that doesn't run does @param {{do: string, [more: string]: any}} act */
      async act(act) {
        if (act.do === "retry") await session.restart();
      }

      // ----------------------------------------------------------- files

      /** Open a file of the kernel's, at a line; a message if JupyterLab can't */
      async open(file, line = 0) {
        const served = this.place?.served(file);
        if (served === undefined) throw new Error(`${file} is outside the folder JupyterLab shows. Open it in another editor.`);
        const widget = await app.commands.execute("docmanager:open", { path: served, factory: "Editor" });
        await widget?.context?.ready;
        const editor = widget?.content?.editor;
        if (!editor) return;
        editor.setCursorPosition({ line, column: 0 });
        editor.revealPosition?.({ line, column: 0 });
        editor.focus();
      }

      /** Show a file of the kernel's in JupyterLab's file browser; in Jupyter Notebook, its folder in a tab of the browser's */
      async reveal(file) {
        const served = this.place?.served(file);
        const { PageConfig, URLExt } = coreutils ?? {};
        if (served !== undefined && app.commands.hasCommand("filebrowser:go-to-path"))
          await app.commands.execute("filebrowser:go-to-path", { path: served });
        else if (served !== undefined && PageConfig?.getOption("notebookPage"))
          window.open(URLExt.join(PageConfig.getBaseUrl(), "tree", URLExt.encodeParts(served.includes("/") ? groups.dir(served) : "")), "_blank", "noopener");
        else this.say(`The files are in ${groups.dir(file)}.`);
      }
    }

    class Homework extends Steps {
      constructor() {
        super({ id: "homework", title: "Homework" });
      }

      async read({ panel }) {
        if (kilojoule.runs === false) throw new Error("Checking a notebook and making the files to turn in start another Python beside the "
          + "notebook's, which a browser's Python can't do. They work in JupyterLab on a computer.");
        const place = await this.locate(panel);
        const file = place.path;
        const handwork = await this.handwork(file);
        const now = await kilojoule.ask("homework.show", { path: file, handwork, format: "" });
        const course = await kilojoule.ask("course.show", { folder: place.folder });
        const listed = [];
        if (course) listed.push(groups.homework.courseGroup(course.root, [groups.homework.updateStep(course.root, course)]));
        listed.push(groups.homework.notebookGroup(now, { file, unsaved: !!panel.context.model.dirty, handwork }));
        if (now.assignment) {
          const made = await kilojoule.ask("homework.made", { folder: now.assignment });
          listed.push(groups.homework.assignmentGroup(now.assignment, now.turn_in, { ...made, handwork: await this.handwork(now.assignment) }));
        }
        return listed;
      }

      /** The hand work chosen for a notebook or an assignment, if it's still there */
      async handwork(what) {
        const file = await recall(`handwork:${what}`);
        if (typeof file !== "string") return undefined;
        const { there } = await kilojoule.ask("files.there", { paths: [file] });
        return there[0] ? file : undefined;
      }

      async act(act) {
        switch (act.do) {
          case "handwork": {
            if (!filebrowser || !documents) throw new Error("This JupyterLab has no file browser to choose a file with.");
            const start = this.place?.served(act.start);
            const picked = await filebrowser.FileDialog.getOpenFiles({
              manager: documents, title: "Your hand work: a PDF", ...(start === undefined ? {} : { defaultPath: start }),
              filter: (model) => (model.type === "directory" || /\.pdf$/i.test(model.name) ? {} : null),
            });
            const chosen = picked.button.accept && picked.value?.find((model) => model.type !== "directory");
            if (chosen) await remember(`handwork:${act.what}`, this.place.local(chosen.path));
            break;
          }
          case "forget-handwork":
            await forget(`handwork:${act.what}`);
            break;
          case "reveal":
            await this.reveal(act.file);
            break;
          case "turn-in": {
            // the student does the uploading, signed in there: nothing is sent from here
            if (act.confirm && !(await agreed(act.confirm))) return;
            const { first } = await kilojoule.ask("homework.made", { folder: groups.dir(act.folder) }); // act.folder is its Submission
            await this.reveal(groups.join(act.folder, first));
            if (/^https?:/.test(act.url)) window.open(act.url, "_blank", "noopener");
            break;
          }
          default:
            await super.act(act);
        }
      }
    }

    class Settings extends Steps {
      constructor() {
        super({ id: "settings", title: "Settings" });
      }

      async read({ panel }) {
        const place = await this.locate(panel);
        const now = await kilojoule.ask("settings.show");
        return groups.settings.groups(now, { notebook: place.path, folder: place.folder });
      }

      async act(act) {
        const notebook = session.panel?.content;
        switch (act.do) {
          case "show":
            await this.open(act.file, act.line);
            break;
          case "setup-line": {
            const at = notebook?.widgets.findLastIndex((cell) => cell.model.type === "code" && /\bsetup\s*\(/.test(cell.model.sharedModel.getSource()));
            if (at === undefined || at < 0) return;
            notebook.activeCellIndex = at;
            notebook.scrollToItem?.(at);
            app.shell.activateById(session.panel.id);
            break;
          }
          case "insert-setup":
            if (notebook) await session.insertCells(notebook, [setup]);
            break;
          case "make": {
            // never over one that's there
            const served = this.place?.served(act.file);
            if (served === undefined) {
              const { made } = await kilojoule.ask("settings.make", { path: act.file, own: act.own });
              this.say(`${made ? "Made" : "It's at"} ${act.file}, outside the folder JupyterLab shows. Open it in another editor.`);
              break;
            }
            const contents = app.serviceManager.contents;
            if (!(await contents.get(served, { content: false }).catch(() => undefined))) {
              const { text } = await kilojoule.ask("settings.template", { own: act.own });
              await contents.save(served, { type: "file", format: "text", content: text });
            }
            await this.open(act.file);
            break;
          }
          case "choose": {
            const labels = act.items.map((item) => (item.detail ? `${item.label}: ${item.detail}` : item.label));
            const current = act.items.findIndex((item) => item.current);
            const { button, value } = await apputils.InputDialog.getItem({ title: act.title, label: `Now: ${act.now}`, items: labels, current: Math.max(current, 0), okLabel: "Choose" });
            const picked = button.accept && act.items[labels.indexOf(value)];
            if (picked && !picked.current) await this.act(picked.act);
            break;
          }
          case "put": {
            if (!notebook) return;
            const cells = notebook.widgets.filter((cell) => cell.model.type === "code");
            const { cell, text } = await kilojoule.ask("settings.put", { cells: cells.map((c) => c.model.sharedModel.getSource()), key: act.key, value: act.value });
            const changed = cells[cell];
            if (text === changed.model.sharedModel.getSource()) return;
            changed.model.sharedModel.setSource(text);
            this.say("It's in the notebook's setup() line now, and applies when that cell runs again.", "Run the cell", async () => {
              this.say("");
              const at = notebook.widgets.indexOf(changed);
              if (at < 0) return;
              app.shell.activateById(session.panel.id);
              notebook.deselectAll();
              notebook.activeCellIndex = at;
              await app.commands.execute("notebook:run-cell");
            });
            break;
          }
          default:
            await super.act(act);
        }
      }
    }

    return { Homework, Settings };
  };
})();
