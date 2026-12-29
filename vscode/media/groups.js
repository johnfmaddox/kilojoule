// What the Homework and Settings views list, from what kiloJoule says of a
// notebook (kilojoule.editor's homework.show, course.show and
// settings.show): each group, its steps, how each stands, and what a step
// does when it's clicked. The VS Code extension and the JupyterLab extension
// both read it, so the two say the same; each draws the list and does the
// steps its own way.
//
// What a step does is written as data:
//   run    a kiloJoule command line (`python -m kilojoule homework check ...`): {module, args, cwd, save, confirm}.
//          save: "notebook" or "all", what to save first. confirm:
//          {message, yes}, to ask before it runs.
//   act    something else, by name: {do: "show", file, line}, ...
//   clear  what its X does, the same way
(function (root, made) {
  if (typeof module === "object" && module.exports) module.exports = made;
  else root.kjGroups = made;
})(typeof self === "undefined" ? this : self, (() => {
  "use strict";

  /**
   * How a step stands. done: nothing to do. look: it ran, and there's
   * something to look at. stale: what it was made from has changed. todo:
   * never run. problem: it can't run. checking: being looked up.
   * @typedef {"done" | "look" | "stale" | "todo" | "problem" | "checking"} State
   * @typedef {{state: State, note: string}} Standing
   * @typedef {{module: string, args: string[], cwd: string, save: "notebook" | "all", confirm?: {message: string, yes: string}}} Run
   * @typedef {{do: string, [more: string]: any}} Act
   *
   * @typedef {object} Step
   * @property {string} id one per list
   * @property {string} label
   * @property {State} [state] none for an action (`act`), which has no state
   * @property {string} [note] beside the label
   * @property {string} [tooltip] Markdown
   * @property {string} [icon] an action's, by its name among VS Code's
   * @property {Run} [run]
   * @property {Act} [act]
   * @property {Act} [clear]
   * @property {boolean} [input] it changes what the group's steps are made from
   * @property {string[]} [covers] steps this one also does, which **Run all** leaves out
   * @property {boolean} [always] **Run all** runs it even if it's done
   *
   * @typedef {{id: string, label: string, note?: string, tooltip?: string, steps: Step[]}} Group
   */

  // ------------------------------------------------------------- paths
  // (the notebook's computer's, with either slash: the kernel may be on Windows and the page not)

  /** A path's last name @param {string} file @param {string} [ending] left off, if it ends with it */
  function base(file, ending = "") {
    const name = file.split(/[\\/]/).filter(Boolean).at(-1) ?? "";
    return ending && name.endsWith(ending) ? name.slice(0, -ending.length) : name;
  }

  /** The folder a path is in @param {string} file */
  function dir(file) {
    const cut = file.replace(/[\\/]+[^\\/]*[\\/]*$/, "");
    if (/^[A-Za-z]:$/.test(cut)) return cut + (file.includes("/") ? "/" : "\\"); // a drive's own folder
    return cut || (/^[\\/]/.test(file) ? file[0] : file);
  }

  /** @param {string} folder @param {string} name */
  const join = (folder, name) => folder.replace(/[\\/]+$/, "") + (folder.includes("\\") && !folder.includes("/") ? "\\" : "/") + name;

  /** A settings file by its folder's name @param {string} file */
  const short = (file) => `${base(dir(file))}/${base(file)}`;

  /** A time in words @param {number} time */
  function ago(time) {
    const then = new Date(time);
    const days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(time).setHours(0, 0, 0, 0)) / 864e5);
    const at = then.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    return days <= 0 ? `today at ${at}` : days === 1 ? `yesterday at ${at}` : then.toLocaleDateString([], { month: "short", day: "numeric" });
  }

  /** Text as Markdown shows it, brackets and all @param {string} text */
  const escaped = (text) => text.replace(/[\\`*_{}[\]()#+.!|<>-]/g, "\\$&");

  // ---------------------------------------------------------- homework

  const NO_SOFTWARE = "Set up the software first";

  /** @param {any} check @param {boolean} unsaved @returns {Standing} */
  function checkState(check, unsaved) {
    if (!check) return { state: "todo", note: "" };
    const found = [
      check.errors ? `${check.errors} ${check.errors === 1 ? "cell" : "cells"} stopped` : "",
      check.answers ? `${check.right} of ${check.answers} right` : check.errors ? "" : "runs from the top",
    ].filter(Boolean).join(", ");
    if (!check.current || unsaved) return { state: "stale", note: `changed since: ${found}` };
    return { state: check.errors || check.right < check.answers ? "look" : "done", note: found };
  }

  /** @param {any} made @param {boolean} unsaved @returns {Standing} */
  function exportState(made, unsaved) {
    if (!made) return { state: "todo", note: "" };
    const when = ago(Date.parse(made.when));
    return made.current && !unsaved ? { state: "done", note: when } : { state: "stale", note: `something changed since ${when}` };
  }

  /** @param {string} format what to make, if the user chose; "" for what the course takes @param {string} [handwork] */
  const exportArguments = (format, handwork) => [...(format ? ["--format", format] : []), ...(handwork ? ["--handwork", handwork] : [])];

  /**
   * A notebook's steps
   * @param {any} now what kiloJoule says of it (homework.show)
   * @param {{file: string, unsaved: boolean, handwork?: string, format?: string}} about the notebook's
   *   path; whether it has changes not saved; the hand work chosen for it; what to make, if the user chose
   * @returns {Group}
   */
  function notebookGroup(now, { file, unsaved, handwork, format = "" }) {
    const made = now.export;
    /** @param {string} command @param {string[]} [more] @returns {Run} */
    const run = (command, more = []) => ({ module: "kilojoule", args: ["homework", command, base(file), ...more], cwd: dir(file), save: "notebook" });
    /** @type {Step[]} */
    const steps = [
      {
        id: "check", label: "Check my answers", ...checkState(now.check, unsaved),
        tooltip: "Runs a copy of the notebook from the top, as **Restart and Run All** does, and says which cells stop and "
          + "which answers are right. Your notebook is saved first, and isn't changed.",
        run: run("check"),
      },
      handworkStep("handwork", file, handwork),
      {
        id: "export", label: "Make the files to turn in", covers: ["check"], ...exportState(made, unsaved),
        ...(now.trouble ? { note: "a PDF needs LaTeX, which isn't here" } : {}),
        tooltip: "Checks the notebook the same way, then puts it, and "
          + ({ html: "a page", pdf: "a PDF", both: "a page and a PDF" }[now.format] ?? "a copy")
          + " anyone can open, in a `Submission` folder beside it." + (now.trouble ? `\n\n${now.trouble}` : ""),
        run: run("export", exportArguments(format, handwork)),
      },
    ];
    if (made?.files?.length) steps.push(openStep("open", join(made.folder, made.files[made.files.length - 1])));
    // an assignment's notebooks are turned in together
    if (made?.files?.length && now.turn_in && !now.assignment) steps.push(turnInStep("turn-in", made.folder, now.turn_in, made.current && !unsaved));
    return { id: `notebook:${file}`, label: base(file, ".ipynb"), note: now.started ? "" : "not started", tooltip: file, steps };
  }

  /**
   * The steps for an assignment's notebooks together
   * @param {string} folder the assignment's @param {any} page where it's turned in, if the course says
   * @param {{made: string, when: number, first: string, handwork?: string, format?: string}} about its
   *   `Submission` folder; when that was last written, 0 for never; a file in it
   * @returns {Group}
   */
  function assignmentGroup(folder, page, { made, when, first, handwork, format = "" }) {
    /** @type {Step[]} */
    const steps = [
      handworkStep("handwork-all", folder, handwork),
      {
        id: "export-all", label: "Make the files for every problem", state: "todo", note: when ? ago(when) : "",
        tooltip: "Checks each problem's notebook you've started, and puts what to turn in for all of them in one `Submission` folder.",
        run: { module: "kilojoule", args: ["homework", "export", folder, ...exportArguments(format, handwork)], cwd: folder, save: "all" },
      },
    ];
    if (when) steps.push(openStep("open-all", join(made, first)));
    if (when && page) steps.push(turnInStep("turn-in-all", made, page, true));
    return { id: `assignment:${folder}`, label: "The whole assignment", note: base(folder), tooltip: folder, steps };
  }

  /** @param {string} id @param {string} what the notebook or the assignment's folder @param {string} [chosen] @returns {Step} */
  function handworkStep(id, what, chosen) {
    return {
      id, label: chosen ? "Hand work" : "Add hand work…", icon: "file-pdf", input: true, note: chosen ? base(chosen) : "if you have any",
      tooltip: "A PDF of the worksheet with your hand work on it, written on a tablet or scanned. Each part's pages go with that part.",
      act: { do: "handwork", what, start: chosen ? dir(chosen) : id === "handwork" ? dir(what) : what },
      clear: chosen ? { do: "forget-handwork", what } : undefined,
    };
  }

  /** @param {string} id @param {string} file @returns {Step} */
  function openStep(id, file) {
    return {
      id, label: "Show the files", icon: "folder-opened", tooltip: `Opens the folder to upload them from: \`${dir(file)}\``,
      act: { do: "reveal", file },
    };
  }

  /**
   * Opens the page to upload the files to, and their folder. The student does
   * the uploading, signed in there: nothing is sent from here.
   * @param {string} id @param {string} folder @param {{url: string, own: boolean}} page
   * @param {boolean} current whether the files are of the notebook as it is @returns {Step}
   */
  function turnInStep(id, folder, page, current) {
    let site = page.url;
    try {
      site = new URL(page.url).host;
    } catch {
      // the course's own words for where
    }
    return {
      id, label: "Turn them in…", icon: "cloud-upload", note: page.own ? site : `${site}: find the assignment there`,
      tooltip: `Opens \`${page.url}\`, and the folder with the files to upload to it.`,
      act: {
        do: "turn-in", folder, url: page.url,
        confirm: current ? undefined : {
          message: "The notebook has changed since these files were made. Make them again to turn in what's in it now.",
          yes: "Turn In the Old Files",
        },
      },
    };
  }

  /**
   * The step that brings a course folder up to date
   * @param {string} root the course folder @param {any} files how it stands (course.show)
   * @param {string} [trouble] why kiloJoule couldn't say @returns {Step}
   */
  function updateStep(root, files, trouble = "") {
    const when = files?.fetched ? files.fetched * 1000 : 0;
    return {
      id: "update", label: "Get the latest files", always: true,
      state: files?.behind ? "stale" : Date.now() - when < 20 * 3600e3 ? "done" : "todo",
      note: trouble === NO_SOFTWARE ? "after the software" : files?.behind ? "there are new files" : when ? ago(when) : "",
      tooltip: "Brings in what your instructor has added or changed. Your work stays: a file you both changed is kept "
        + "beside the new one, as `name (mine)`.",
      run: {
        module: "kilojoule", args: ["course", "update"], cwd: root, save: "all",
        confirm: files?.ahead ? {
          message: `You've made ${files.ahead === 1 ? "a commit" : `${files.ahead} commits`} in ${base(root)}. Getting the latest `
            + "files turns that back into changes in your files; nothing in them is lost.",
          yes: "Get the Latest Files",
        } : undefined,
      },
    };
  }

  /** @param {string} root the course folder @param {Step[]} steps @returns {Group} */
  const courseGroup = (root, steps) => ({ id: "course", label: "Course files", note: base(root), tooltip: root, steps });

  /**
   * A notebook kiloJoule couldn't say anything of
   * @param {string} file @param {string} trouble why @param {Act} act what clicking it does @returns {Group}
   */
  function troubleGroup(file, trouble, act) {
    /** @type {Step} */
    const step = trouble === NO_SOFTWARE
      ? { id: "trouble", label: trouble, icon: "arrow-up", act: { do: "nothing" } }
      : { id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: trouble, tooltip: escaped(trouble), act };
    return { id: `notebook:${file}`, label: base(file, ".ipynb"), tooltip: file, steps: [step] };
  }

  // ---------------------------------------------------------- settings

  const ICONS = { profiles: "bookmark", conventions: "law", homework: "checklist", problems: "library", grading: "edit" };

  /**
   * The settings files that apply, what's in each, and what the notebook's setup() line made of them
   * @param {any} now what kiloJoule says (settings.show)
   * @param {{notebook?: string, folder?: string}} about the notebook's path, if one is in use, and the folder
   *   a new settings file would go in
   * @returns {Group[]}
   */
  function settingsGroups(now, { notebook, folder }) {
    const groups = now.files.map(fileGroup);
    const offered = (notebook && now.options) || []; // (an older kiloJoule has none to offer)
    if (notebook) groups.unshift(setupGroup(notebook, now.notebook, offered), ...offered.map((group) => optionGroup(group, now.notebook)));
    /** @type {Step[]} */
    const missing = [];
    if (folder && !now.files.some((f) => !f.own))
      missing.push({ id: "new-course", label: "Make one for this folder…", icon: "new-file", note: "units, a textbook, homework",
        tooltip: `Settings for the notebooks in \`${folder}\` and the folders in it, to be used by those that name its profile.`,
        act: { do: "make", file: join(folder, "kilojoule.toml"), own: false } });
    if (!now.files.some((f) => f.own))
      missing.push({ id: "new-own", label: "Make my own…", icon: "account", note: "how results look, in every notebook",
        tooltip: `Your own settings, for every notebook on this computer: \`${now.own}\``, act: { do: "make", file: now.own, own: true } });
    if (missing.length) groups.push({ id: "new", label: "No file yet", steps: missing });
    return groups;
  }

  /** Where a setting is from @param {string} source @param {any} now the notebook's setup() */
  const from = (source, now) => (source === "profile" ? `the profile \`${now.profile}\`` : source === "preset" ? `the preset \`${now.preset}\``
    : source === "setup()" ? "the notebook's `setup()`" : source || "kiloJoule");

  /**
   * Settings to pick a value for, from a list: what's picked is written into the notebook's setup() line
   * @param {any} group one of settings.show's options @param {any} now the notebook's setup() @returns {Group}
   */
  function optionGroup(group, now) {
    return { id: `options:${group.id}`, label: group.label, steps: group.options.map((o) => {
      const short = { profile: `profile ${now.profile}`, preset: `preset ${now.preset}` }[o.source] ?? o.source;
      /** @type {{label: string, detail: string, current: boolean, act: Act}[]} */
      const items = o.choices.map((c) => ({ label: capital(c.label), detail: c.detail,
        current: o.waiting ? c.label === o.waiting : c.value === o.value, act: { do: "put", key: o.key, value: c.value } }));
      if (o.written) items.push({ label: "Take it out of setup()", detail: "What the profile, your own settings or kiloJoule gives applies again", current: false,
        act: { do: "put", key: o.key, value: null } });
      if (o.at) items.push({ label: `Go to ${base(o.at.file)}`, detail: `Where ${plain(from(o.source, now))} sets it`, current: false,
        act: { do: "show", file: o.at.file, line: o.at.line } });
      return {
        id: `option:${o.key}`, label: o.label, icon: o.source ? "symbol-property" : "circle-small",
        ...(o.waiting ? { state: "stale", note: `${o.waiting}, once setup() runs again` } : { note: short ? `${o.text} · ${short}` : o.text }),
        tooltip: `${escaped(capital(o.doc))}\n\nFrom ${from(o.source, now)}${o.source ? `; kiloJoule's own is: ${escaped(o.default)}` : ""}. Click to change it for this notebook.\n\n\`${o.key}\``,
        act: { do: "choose", title: o.label, now: o.waiting ?? o.text, items },
      };
    }) };
  }

  /** @param {string} text */
  const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
  /** @param {string} text */
  const plain = (text) => text.replaceAll("`", "");

  /**
   * What the notebook's setup() line gives it
   * @param {string} file the notebook's @param {any} now @param {any[]} offered the groups of settings listed after it @returns {Group}
   */
  function setupGroup(file, now, offered) {
    const listed = new Set(offered.flatMap((group) => group.options.map((o) => o.key)));
    if (listed.size) listed.add("display.show"); // the same thing in letters
    /** @type {Step[]} */
    const steps = [];
    /** @type {Act} */
    const setup = { do: "setup-line" };
    /** @param {{file: string, line: number}} at @returns {Act} */
    const show = (at) => ({ do: "show", file: at.file, line: at.line });
    if (!now) {
      steps.push({ id: "setup", label: "No setup() line yet", icon: "info", note: "insert the setup cell",
        tooltip: "Until the notebook has one, kiloJoule's defaults apply.", act: { do: "insert-setup" } });
    } else {
      if (now.profile)
        steps.push(now.at
          ? { id: "profile", label: `Profile ${now.profile}`, icon: "bookmark", note: `from ${short(now.at.file)}`,
            tooltip: `\`${now.at.file}\``, act: show(now.at) }
          : { id: "profile", label: `Profile ${now.profile}`, state: "look", note: "no settings file here defines it",
            tooltip: "`setup()` warns, and goes on with the preset's defaults. Click to see the line.", act: setup });
      for (const { key, value, doc, source, at } of now.applied)
        if (!listed.has(key)) steps.push({ id: `set:${key}`, label: key, icon: "symbol-property", note: value,
          tooltip: `${doc}\n\nFrom ${from(source, now)}.`, act: at ? show(at) : setup });
      if (!steps.length) steps.push({ id: "setup", label: "setup()", icon: "symbol-property", note: "nothing else changed", act: setup });
    }
    return { id: "notebook", label: "This notebook", note: base(file, ".ipynb"), tooltip: file, steps };
  }

  /** A settings file's group: what's wrong with it, then what's in it @param {any} file @returns {Group} */
  function fileGroup(file) {
    const id = (what) => `${file.path}:${what}`;
    /** @param {number} line @returns {Act} */
    const show = (line) => ({ do: "show", file: file.path, line });
    const wrong = file.findings.length;
    /** @type {Step[]} */
    const steps = file.findings.map((f, n) => ({
      id: id(`finding${n}`), label: `Line ${f.start[0] + 1}`, state: f.severity === "error" ? "problem" : "look", note: f.message,
      tooltip: escaped(f.message), act: show(f.start[0]) }));
    for (const s of file.sections) {
      const [kind, name] = s.path;
      steps.push({
        id: id(s.name), label: kind === "profiles" ? `Profile ${name}` : kind === "conventions" ? `Convention ${name}` : `[${s.name}]`,
        icon: s.applies ? ICONS[kind] ?? "settings" : "circle-slash", note: s.applies ? s.text : "does nothing here",
        tooltip: s.applies ? `\`${s.text}\`` : "See what's wrong with this file, above.", act: show(s.line) });
    }
    if (!steps.length) steps.push({ id: id("empty"), label: "Nothing set", icon: "dash", act: show(0) });
    return { id: `file:${file.path}`, label: file.own ? "My own settings" : short(file.path),
      note: wrong ? `${wrong} to look at` : file.own ? "every notebook" : "", tooltip: file.path, steps };
  }

  /** The Settings view when kiloJoule can't say @param {string} why @param {Act} act what clicking it does @returns {Group[]} */
  const settingsTrouble = (why, act) => [{ id: "trouble", label: "Settings", steps: [{
    id: "trouble", label: "kiloJoule isn't ready", state: "problem", note: why, tooltip: escaped(why), act }] }];

  return {
    NO_SOFTWARE, ago, base, dir, join,
    homework: { notebookGroup, assignmentGroup, courseGroup, updateStep, troubleGroup },
    settings: { groups: settingsGroups, trouble: settingsTrouble },
  };
})());
