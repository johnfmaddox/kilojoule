// @ts-check
// The Course view: from a course file to the students' repository
// (kilojoule/course.py)
"use strict";

const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { problemFolder } = require("./build");
const { escaped, openFile, showText, standing, toCheck } = require("./show");

const COURSE = ["-P", "-m", "kilojoule", "course"];
const MOST = 15; // builds listed one by one

class Course {
  /** @param {any} kit */
  constructor(kit) {
    this.kit = kit;
    /** @type {() => any} */
    this.done = () => {}; // told when something was built
    /** @type {any} */
    this.known = undefined; // how the course file stood when last asked
    this.view = new kit.StepsView("kilojoule-instructor.course", () => this.read(), kit.log);
    this.watching = [
      this.view,
      vscode.commands.registerCommand("kilojoule-instructor.course.open", () => vscode.commands.executeCommand("kilojoule-instructor.course.focus")),
      vscode.commands.registerCommand("kilojoule-instructor.course.choose", () => this.choose()),
      vscode.commands.registerCommand("kilojoule-instructor.course.again", () => this.changed()),
    ];
  }

  /** Something it's made from has changed: ask again how it stands */
  changed() {
    this.known = undefined;
    return this.view.refresh();
  }

  /** The course file: one opened, else one around the file in use, else the one used last */
  async file() {
    const { subject, memory, kilojoule } = this.kit;
    const kept = memory.get("course");
    if (subject.course && fs.existsSync(subject.course)) {
      if (kept !== subject.course) await memory.update("course", subject.course);
      return subject.course;
    }
    const found = subject.folder ? (await kilojoule.ask("course.files", { folder: subject.folder })).files : [];
    if (typeof kept === "string" && fs.existsSync(kept) && (!found.length || found.some((f) => path.relative(f, kept) === ""))) return kept;
    return found[0];
  }

  async choose() {
    const folder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? this.kit.subject.folder;
    let found = [];
    try {
      if (folder) {
        await this.kit.kilojoule.start(vscode.Uri.file(path.join(folder, "notebook.ipynb")));
        found = (await this.kit.kilojoule.ask("course.files", { folder })).files;
      }
    } catch (error) {
      this.kit.log.info(`course.files: ${error?.message ?? error}`);
    }
    const picked = await vscode.window.showQuickPick([
      ...found.map((file) => ({ label: path.basename(file, ".md"), description: path.dirname(file), file })),
      { label: "Another file…", description: "", file: "" }], { title: "The course file" });
    if (!picked) return;
    const file = picked.file || (await vscode.window.showOpenDialog({ title: "The course file", filters: { Markdown: ["md"] },
      defaultUri: folder ? vscode.Uri.file(folder) : undefined }))?.[0]?.fsPath;
    if (!file) return;
    this.kit.subject.course = file;
    await this.changed();
  }

  /** How things stand: the view's groups */
  async read() {
    const { kilojoule, subject, memory } = this.kit;
    const where = subject.course ?? (subject.folder ? path.join(subject.folder, "notebook.ipynb") : memory.get("course"));
    if (!where) return [];
    let file, findings;
    try {
      await kilojoule.start(vscode.Uri.file(where));
      file = await this.file();
      if (!file) return [];
      ({ findings } = await kilojoule.ask("settings.check", { path: file, text: fs.readFileSync(file, "utf8") }));
    } catch (error) {
      const why = String(error?.message ?? error);
      return [{ id: "trouble", label: "Course", steps: [{ id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: why, tooltip: why,
        act: () => vscode.commands.executeCommand("kilojoule.choosePython") }] }];
    }
    const errors = findings.some((f) => f.severity === "error");
    if (!errors) this.look(file);
    const known = this.known?.file === file ? this.known : undefined;
    const groups = [this.courseGroup(file, findings, errors, known)];
    if (errors || !known) return groups;
    const due = (known.builds ?? []).filter((item) => item.state !== "built");
    if (due.length) groups.push(this.dueGroup(file, due));
    if (known.publishing?.coming.length) groups.push(comingGroup(file, known.publishing.coming));
    return groups;
  }

  /** Ask how the course stands, unless that was just done, and show it once it's known @param {string} file */
  look(file) {
    const old = this.known?.file === file ? this.known : undefined;
    if (old && (old.asking || Date.now() - old.at < 3000)) return;
    const asked = { ...old, file, asking: true };
    this.known = asked;
    const { kilojoule } = this.kit;
    /** @param {any} got */
    const show = (got) => {
      if (this.known !== asked) return; // asked again since
      this.known = { file, at: Date.now(), ...got };
      this.view.refresh(true);
    };
    kilojoule.ask("course.builds", { path: file }).then(async ({ items }) => {
      show({ builds: items, publishing: await kilojoule.ask("course.publishing", { path: file }) });
    }).catch((error) => show({ trouble: String(error?.message ?? error) }));
  }

  /** A command line, run in the course file's folder @param {string} file @param {string[]} what */
  command(file, [verb, ...more]) {
    return async () => {
      await vscode.workspace.saveAll(false);
      return {
        program: await this.kit.findPython(vscode.Uri.file(file)), cwd: path.dirname(file),
        args: [...COURSE, verb, path.basename(file), ...more], after: () => this.after(),
      };
    };
  }

  /** git, in the course file's folder @param {string} file @param {string[]} args */
  git(file, args) {
    return { program: "git", args, cwd: path.dirname(file), after: () => this.after() };
  }

  after() {
    this.known = undefined;
    this.done();
  }

  /** @param {string} file @param {any[]} findings @param {boolean} errors @param {any} known */
  courseGroup(file, findings, errors, known) {
    /** @type {any[]} */
    const steps = [
      { id: "file", label: "Course file", icon: "book", note: path.basename(file), tooltip: "What students get, and when.", act: () => openFile(file) },
      ...findings.map((f, n) => ({
        id: `finding${n}`, label: `Line ${f.start[0] + 1}`, state: f.severity === "error" ? "problem" : "look",
        note: f.message, tooltip: escaped(f.message), act: () => openFile(file, f.start[0]) })),
    ];
    const group = { id: `course:${file}`, label: known?.publishing?.title ?? path.basename(file, ".md"), tooltip: file, steps };
    if (errors) return group; // it can't be followed until they're put right
    if (known?.trouble) {
      steps.push({ id: "trouble", label: "It can't be looked over", state: "problem", note: known.trouble, tooltip: escaped(known.trouble),
        act: () => this.changed() });
      return group;
    }
    steps.push(this.buildStep(file, known?.builds), ...this.publishSteps(file, known?.publishing));
    return group;
  }

  /** @param {string} file @param {any[] | undefined} builds */
  buildStep(file, builds) {
    const due = builds?.filter((item) => item.state !== "built").length ?? 0;
    const stands = !builds ? { state: "checking", note: "" }
      : due ? { state: "stale", note: `${due} of ${builds.length}` } : { state: "done", note: `all ${builds.length} are up to date` };
    return {
      id: "build", label: "Build what's out of date", ...stands,
      tooltip: "Builds each problem, version and assignment the course file lists, released or not, that isn't built or whose files "
        + "have changed since.",
      command: this.command(file, ["build"]),
    };
  }

  /** @param {string} file @param {any} now */
  publishSteps(file, now) {
    if (!now) return [{ id: "publish", label: "Publish", state: "checking", act: () => {} }];
    const { clone } = now;
    const counts = Object.entries({ added: "to add", updated: "to update", removed: "to remove" })
      .filter(([k]) => now[k].length).map(([k, words]) => `${now[k].length} ${words}`).join(", ");
    /** @type {any[]} */
    const steps = [];
    if (now.repo && !fs.existsSync(clone.folder)) steps.push(this.cloneStep(file, now));
    steps.push(
      {
        id: "preview", label: "See what would be published…", icon: "preview", note: "on a date you choose",
        tooltip: "Lists what publishing would add, update and remove, on a date you give. Nothing is written.",
        command: async () => {
          const on = await vscode.window.showInputBox({
            title: "See what would be published", prompt: "As of this date", value: isoDay(new Date()),
            validateInput: (text) => /^\d{4}-\d\d-\d\d$/.test(text.trim()) && !isNaN(Date.parse(text.trim())) ? "" : "A date, as 2027-02-16",
          });
          return on ? this.command(file, ["publish", "--dry-run", "--on", on.trim()])() : undefined;
        },
      },
      {
        id: "publish", label: "Publish", state: counts ? "todo" : now.kept.length ? "look" : "done", note: counts || "nothing new",
        tooltip: "Copies what's released into the copy of the students' repository on this computer, and commits it there. Students get "
          + `it when you push. It asks first.\n\n\`${clone.folder}\``,
        command: async () => (counts && !(await this.agreedTo(now, counts)) ? undefined : this.command(file, ["publish"])()),
      },
      ...now.kept.map((line, n) => ({
        id: `kept${n}`, label: "Left as it is", state: "look", note: line, tooltip: escaped(line),
        act: () => openFile(path.join(clone.folder, line.slice(0, line.lastIndexOf(": ")))) })),
      ...toCheck("publish", now.warnings, () => showText(now.warnings.map((w) => `- ${w}`).join("\n"))),
      this.pushStep(file, now));
    return steps;
  }

  /** @param {string} file @param {any} now */
  cloneStep(file, now) {
    const step = { id: "clone", label: "Get a copy of the students' repository",
      tooltip: `Clones ${now.repo} for publishing to write in. Make it on GitHub first, empty.` };
    return now.clone.git ? { ...step, state: "todo", command: async () => this.git(file, ["clone", now.repo, now.clone.folder]) }
      : { ...step, state: "problem", note: "git isn't installed: how to get it",
        act: () => vscode.env.openExternal(vscode.Uri.parse("https://git-scm.com/downloads")) };
  }

  /** Whether to publish, once what it would do is said @param {any} now @param {string} counts */
  async agreedTo(now, counts) {
    const n = now.warnings.length;
    const warned = n ? `\n\nTo check first: ${now.warnings[0]}${n > 1 ? ` (and ${n - 1} more)` : ""}` : "";
    const answer = await vscode.window.showWarningMessage(`Publish to ${path.basename(now.clone.folder)}: ${counts}?`, {
      modal: true, detail: `It's written and committed in the copy on this computer. Students get it when you push.${warned}`,
    }, "Publish", "See the List");
    if (answer === "See the List") {
      const list = (title, names) => (names.length ? [`## ${title}`, "", ...names.map((name) => `- ${name}`), ""] : []);
      await showText([`# What publishing would do: ${now.title}`, "", ...list("Check", now.warnings), ...list("Added", now.added),
        ...list("Updated", now.updated), ...list("Removed", now.removed), ...list("Left as they are", now.kept)].join("\n"));
    }
    return answer === "Publish";
  }

  /** @param {string} file @param {any} now */
  pushStep(file, now) {
    const { clone } = now;
    const step = { id: "push", label: "Push to the students", tooltip: "Sends what's published to the repository on the web (`git push`). It asks first." };
    if (!now.repo && !clone.remote) return { ...step, state: "problem", note: "the course file has no repo: yet", act: () => openFile(file, 1) };
    if (!clone.exists || clone.empty) return { ...step, icon: "cloud-upload", note: "once it's published", act: () => {} };
    if (!clone.remote)
      return {
        ...step, id: "link", label: "Link the copy to the repository", state: "todo", note: now.repo,
        tooltip: "Tells git where to push the copy on this computer.",
        command: async () => this.git(file, ["-C", clone.folder, "remote", "add", "origin", now.repo]),
      };
    const name = clone.remote.replace(/^.*[/:\\]([^/\\]+[/\\][^/\\]+?)(\.git)?$/, "$1");
    const commits = (/** @type {number} */ n) => `${n} ${n === 1 ? "commit" : "commits"}`;
    const stands = clone.behind ? { state: "problem", note: `${name} has ${commits(clone.behind)} this copy doesn't: pull first` }
      : clone.ahead === 0 ? { state: "done", note: name }
        : { state: "todo", note: clone.ahead ? `${commits(clone.ahead)} to ${name}` : `${name}, for the first time` };
    return {
      ...step, ...stands,
      command: async () => (await this.kit.agreed(`Push to ${clone.remote}? Students get it with their next update.`, "Push")
        ? this.git(file, ["-C", clone.folder, "push", "--set-upstream", "origin", "HEAD"]) : undefined),
    };
  }

  /** What's out of date, to build one at a time @param {string} file @param {any[]} due */
  dueGroup(file, due) {
    const steps = due.slice(0, MOST).map((item) => {
      const what = item.version ? problemFolder(item) : item.path;
      return {
        id: `due:${item.path}:${item.version}`, label: item.name + (item.version ? `, version ${item.version}` : ""),
        ...standing(item, this.kit.ago), tooltip: `\`${item.path}\``,
        command: async () => {
          await vscode.workspace.saveAll(false);
          return {
            program: await this.kit.findPython(vscode.Uri.file(file)), cwd: path.dirname(what),
            args: ["-P", "-m", "kilojoule", "assignments", "build", path.basename(what), ...(item.version ? ["--version", item.version] : [])],
            after: () => this.after(),
          };
        },
      };
    });
    return { id: `due:${file}`, label: "Out of date", note: due.length > MOST ? `the first ${MOST} of ${due.length}` : "", steps };
  }

  dispose() {
    for (const w of this.watching) w.dispose();
  }
}

/** What's released later @param {string} file @param {any[]} coming */
function comingGroup(file, coming) {
  const steps = coming.map((c, n) => {
    const [year, month, day] = c.date.split("-").map(Number);
    return {
      id: `coming:${n}`, label: new Date(year, month - 1, day).toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" }),
      icon: c.what === "solutions" ? "key" : "calendar", note: c.what === "solutions" ? `${c.name}, solutions` : c.name,
      tooltip: `\`${c.folder}\``, act: () => openFile(file, c.line),
    };
  });
  return { id: `coming:${file}`, label: "Coming up", steps };
}

/** @param {Date} date */
const isoDay = (date) => `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;

module.exports = { Course };
