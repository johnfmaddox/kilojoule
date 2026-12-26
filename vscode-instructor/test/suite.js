// @ts-check
// Tests run inside VS Code (tools/test_vscode.py): a small course, built and
// published with the kiloJoule in this repository
"use strict";

const assert = require("assert");
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");
const vscode = require("vscode");

const folder = /** @type {string} */ (process.env.KJ_TEST_FOLDER);
const course = path.join(folder, "me 999");
const COURSE = path.join(course, "ME999-2027sp.md");
const REPO = path.join(folder, "web", "ME999-2027sp.git");
const tests = [];
const test = (name, run) => tests.push({ name, run });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Wait until `check` gives something @template T @param {() => T | Promise<T>} check @returns {Promise<NonNullable<T>>} */
async function until(check, what, seconds = 30) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(50)) {
    const got = await check();
    if (got) return /** @type {any} */ (got);
  }
  throw new Error(`waited ${seconds} s for ${typeof what === "function" ? what() : what}`);
}

/** With `--hold place`, wait there to be looked at, until a file named go is in the folder @param {string} place */
async function hold(place) {
  if (process.env.KJ_TEST_HOLD === place) await until(() => fs.existsSync(path.join(folder, "go")), "the views to be looked at", 900);
}

/** Write a problem folder @param {string} where @param {string} name @param {string} given */
function problem(where, name, given = "V = Quantity(15, 'm/s')") {
  const cell = (type, source) => ({ cell_type: type, id: `c${Math.random().toString(36).slice(2, 8)}`, metadata: {}, source,
    ...(type === "code" ? { execution_count: null, outputs: [] } : {}) });
  fs.mkdirSync(path.join(course, where, name), { recursive: true });
  const file = path.join(course, where, name, `${name}.ipynb`);
  fs.writeFileSync(file, JSON.stringify({ nbformat: 4, nbformat_minor: 5,
    metadata: { kernelspec: { name: "python3", display_name: "Python 3" }, language_info: { name: "python" } }, cells: [
      cell("markdown", `# ${name}\nAir flows over it.`),
      cell("code", "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup('heat transfer')\nQuantity = kj.Quantity"),
      cell("markdown", "## Given"), cell("code", `%%showcalc\n${given}`),
      cell("markdown", "## Find\n(a) twice the speed"), cell("markdown", "## Solution"),
      cell("markdown", "### (a) Twice the speed"), cell("code", "%%showcalc\nV_2 = 2*V  #[4 find]"),
    ] }, null, 1));
  return file;
}

/** The answers a dialog would get, one each, in place of asking @param {string} name @param {any[]} answers */
async function answering(name, answers, run) {
  const real = vscode.window[name];
  const asked = [];
  vscode.window[name] = async (...said) => {
    asked.push(said);
    return answers.shift();
  };
  try {
    await run();
  } finally {
    vscode.window[name] = real;
  }
  return asked;
}

/** @param {string} file */
async function openNotebook(file) {
  const editor = await vscode.window.showNotebookDocument(await vscode.workspace.openNotebookDocument(vscode.Uri.file(file)));
  await until(() => vscode.window.activeNotebookEditor === editor, "the notebook");
  return editor;
}

const openText = async (file) => vscode.window.showTextDocument(await vscode.workspace.openTextDocument(vscode.Uri.file(file)));

/** A view's steps, as label and state @param {any} group */
const steps = (group) => group.steps.map((s) => [s.label, s.state]);

/** The view's group of this name, once it's there @param {any} view @param {string} label @param {(group: any) => any} [check] */
const group = (view, label, check = () => true, seconds = 60) => until(() => {
  const found = view.groups.find((g) => g.label === label);
  return found && check(found) ? found : undefined;
}, () => `${label}, not ${JSON.stringify(view.groups.map((g) => [g.label, steps(g)]))}`, seconds);

const labeled = (g, label) => g.steps.find((s) => s.label === label);
/** The Course view's steps, once they're known */
const known = (check = (_) => true) => group(api.course.view, "ME 999 Tests, Spring 2027",
  (g) => labeled(g, "Publish") && !g.steps.some((s) => s.state === "checking") && check(g), 90);

let api, fin, wire;

test("the Build view shows a problem that isn't built, and builds it", async () => {
  await openNotebook(wire);
  await vscode.commands.executeCommand("kilojoule-instructor.build.open");
  const { view } = api.build;
  let g = await group(view, "Wire", undefined, 90);
  await view.run(labeled(g, "Run it, and build it as a problem"));
  g = await group(view, "Wire", (g) => /done|look/.test(g.steps[0].state));
  assert.deepStrictEqual(steps(g).filter(([label]) => label !== "Check").map(([label]) => label), ["Build it", "Run it from the top, then build", "Open…"]);
  assert.ok(fs.existsSync(path.join(course, "Examples", "Wire", "Student", "Wire.ipynb")));
  assert.match(labeled(g, "Open…").note, /student version/);
  assert.strictEqual(view.failed.size, 0);
});

test("a change not saved yet puts it out of date, and Run all saves and builds it", async () => {
  const editor = await until(() => vscode.window.visibleNotebookEditors.find((e) => e.notebook.uri.fsPath.endsWith("Wire.ipynb")), "the notebook");
  const edit = new vscode.WorkspaceEdit();
  edit.replace(editor.notebook.cellAt(0).document.uri, new vscode.Range(1, 0, 1, 3), "Water");
  await vscode.workspace.applyEdit(edit);
  const { view } = api.build;
  await view.refresh();
  assert.match(labeled(view.groups[0], "Build it").note, /changes to save|changed/);
  await view.runAll(view.groups[0]);
  await group(view, "Wire", (g) => /done|look/.test(g.steps[0].state));
  assert.match(fs.readFileSync(path.join(course, "Examples", "Wire", "Student", "Wire.ipynb"), "utf8"), /Water flows/);
});

test("another version is made, with its letter checked", async () => {
  await openNotebook(fin);
  const { view } = api.build;
  let g = await group(view, "Fin", (g) => labeled(g, "Make another version…"));
  const making = labeled(g, "Make another version…");
  await answering("showInputBox", [undefined], async () => assert.strictEqual(await view.run(making), false));
  assert.strictEqual(view.failed.size, 0); // the user decided not to
  const [[box]] = await answering("showInputBox", ["b"], () => view.run(making));
  assert.strictEqual(box.value, "B");
  assert.ok(box.validateInput("A") && !box.validateInput("c"));
  g = await group(view, "Fin", (g) => labeled(g, "Version B"));
  assert.match(labeled(g, "Version B").state, /done|look/);
  assert.strictEqual(labeled(g, "Build it").state, "todo"); // it's still not built itself
});

test("an assignment's group follows its file, or a problem in it", async () => {
  const { view } = api.build;
  await group(view, "Homework 1");
  assert.deepStrictEqual(view.groups.map((g) => g.label), ["Fin", "Homework 1"]);
  await openText(path.join(course, "Homework", "Homework 1.md"));
  let g = await until(() => view.groups.length === 1 && view.groups[0], "the assignment alone");
  assert.deepStrictEqual(steps(g), [["Fin", "todo"], ["Numbered copies for a class list…", undefined], ["Build the assignment", "todo"], ["Open…", undefined]]);
  const roster = path.join(folder, "names.csv");
  fs.writeFileSync(roster, "Name\nAda Example\n");
  await answering("showOpenDialog", [[vscode.Uri.file(roster)]], () => view.run(g.steps[1]));
  assert.strictEqual(view.groups[0].steps[1].note, "names.csv");
  assert.deepStrictEqual((await labeled(view.groups[0], "Build the assignment").command()).args.slice(-2), ["--roster", vscode.Uri.file(roster).fsPath]);
  await view.clear(view.groups[0].steps[1]);
  await view.runAll(view.groups[0]);
  g = await group(view, "Homework 1", (g) => /done|look/.test(labeled(g, "Build the assignment").state));
  assert.match(labeled(g, "Fin").state, /done|look/);
  await hold("build");
});

test("a course file's and an assignment's mistakes are underlined", async () => {
  const marks = (editor) => vscode.languages.getDiagnostics(editor.document.uri).filter((d) => d.source === "kiloJoule");
  const editor = await openText(path.join(course, "Homework", "Homework 1.md"));
  const line = editor.document.getText().split(/\r?\n/).findIndex((l) => l.includes("- Fin"));
  await editor.edit((e) => e.replace(editor.document.lineAt(line).range, "  - Fan"));
  await until(() => marks(editor).length, "the mistake to be marked", 60);
  assert.strictEqual(marks(editor)[0].range.start.line, line);
  assert.match(marks(editor)[0].message, /Fan/);
  await editor.edit((e) => e.replace(editor.document.lineAt(line).range, "  - Fin"));
  await until(() => !marks(editor).length, "the mark to go");
  await editor.document.save();
  // other Markdown is left alone
  const other = await openText(path.join(course, "notes.md"));
  await sleep(1500);
  assert.deepStrictEqual(marks(other), []);
});

test("the Course view finds the course file, and builds what's out of date", async () => {
  await openNotebook(wire);
  await vscode.commands.executeCommand("kilojoule-instructor.course.open");
  const { view } = api.course;
  await openText(path.join(course, "Homework", "Homework 1.md")); // the course file is found from here too
  fs.appendFileSync(wire, "\n");
  await vscode.commands.executeCommand("kilojoule-instructor.course.again");
  let g = await known((g) => labeled(g, "Build what's out of date").state === "stale");
  assert.strictEqual(labeled(g, "Course file").note, "ME999-2027sp.md");
  assert.deepStrictEqual(view.groups.find((x) => x.label === "Out of date").steps.map((s) => s.label), ["Wire"]);
  const [coming] = view.groups.find((x) => x.label === "Coming up").steps;
  assert.match(`${coming.label} ${coming.note}`, /Feb.*Homework 1$/);
  await view.run(labeled(g, "Build what's out of date"));
  g = await known((g) => labeled(g, "Build what's out of date").state === "done");
  assert.strictEqual(view.failed.size, 0);
});

test("nothing is published or pushed until it's agreed to", async () => {
  const { view, kit } = api.course;
  let g = await known();
  assert.strictEqual(labeled(g, "Get a copy of the students' repository").state, "todo");
  assert.strictEqual(await view.run(labeled(g, "Get a copy of the students' repository")), true);
  const clone = path.join(course, "ME999-2027sp");
  g = await known((g) => !labeled(g, "Get a copy of the students' repository"));
  assert.match(labeled(g, "Publish").note, /^\d+ to add$/);
  const asked = await answering("showWarningMessage", [undefined], async () => {
    assert.strictEqual(await view.run(labeled(g, "Publish")), false);
  });
  assert.match(asked[0][0], /Publish to ME999-2027sp: \d+ to add\?/);
  assert.deepStrictEqual(fs.readdirSync(clone), [".git"]);
  assert.strictEqual(labeled(g, "Push to the students").note, "once it's published");
  await hold("course");

  await answering("showWarningMessage", ["Publish"], () => view.run(labeled(g, "Publish")));
  g = await known((g) => labeled(g, "Publish").state === "done");
  assert.ok(fs.existsSync(path.join(clone, "Examples", "Wire", "Student", "Wire.ipynb")));
  assert.ok(!fs.existsSync(path.join(clone, "Homework"))); // released in February
  const push = labeled(g, "Push to the students");
  assert.match(push.note, /ME999-2027sp, for the first time/);
  const git = (...args) => execFileSync("git", ["-C", REPO, ...args], { encoding: "utf8" });
  const real = kit.agreed;
  try {
    kit.agreed = async () => false;
    assert.strictEqual(await view.run(push), false);
    assert.strictEqual(git("branch", "--list").trim(), "");
    kit.agreed = async () => true;
    assert.strictEqual(await view.run(push), true);
  } finally {
    kit.agreed = real;
  }
  assert.notStrictEqual(git("branch", "--list").trim(), "");
  g = await known((g) => labeled(g, "Push to the students").state === "done");
});

test("what would be published is shown for a date", async () => {
  const { view } = api.course;
  const g = await known();
  const command = labeled(g, "See what would be published…").command;
  const [[box]] = await answering("showInputBox", ["2027-03-01"], async () => {
    assert.deepStrictEqual((await command()).args.slice(-4), ["ME999-2027sp.md", "--dry-run", "--on", "2027-03-01"]);
  });
  assert.ok(box.validateInput("March") && !box.validateInput("2027-03-01"));
  assert.strictEqual(view.running, undefined);
});

test("a course file with a mistake says what, and offers nothing to do until it's right", async () => {
  const text = fs.readFileSync(COURSE, "utf8");
  try {
    fs.writeFileSync(COURSE, text.replace("Examples/Wire", "Examples/Wyre"));
    await vscode.commands.executeCommand("kilojoule-instructor.course.again");
    const g = await group(api.course.view, "ME999-2027sp", (g) => g.steps.some((s) => s.state === "problem"));
    assert.deepStrictEqual(steps(g), [["Course file", undefined], [`Line ${text.split("\n").findIndex((l) => l.includes("Wire")) + 1}`, "problem"]]);
    await g.steps[1].act();
    const editor = await until(() => vscode.window.visibleTextEditors.find((e) => e.document.uri.fsPath.endsWith("2027sp.md")), "the course file");
    assert.match(editor.document.lineAt(editor.selection.active.line).text, /Wyre/);
  } finally {
    fs.writeFileSync(COURSE, text);
  }
});

function makeCourse() {
  wire = problem("Examples", "Wire");
  fin = problem("Homework", "Fin", "V = Quantity(15, 'm/s')  #[vary=5,10,15,20]");
  fs.mkdirSync(path.join(course, "Homework", "Fin", "Instructor")); // a problem folder, not built
  fs.writeFileSync(path.join(course, "notes.md"), "---\ntitle: Notes\n---\nNothing to check.\n");
  fs.writeFileSync(path.join(course, "Homework", "Homework 1.md"), "---\ntitle: Homework 1\nproblems:\n  - Fin\n---\nShow your work.\n");
  fs.mkdirSync(path.dirname(REPO), { recursive: true });
  execFileSync("git", ["init", "--quiet", "--bare", REPO]);
  fs.writeFileSync(COURSE, ["---", "title: ME 999 Tests, Spring 2027", `repo: ${REPO.replaceAll("\\", "/")}`, "clone: ME999-2027sp", "solutions: true",
    "contents:", "  Examples:", "    - Examples/Wire", "  Homework:", "    - path: Homework/Homework 1.md", "      release: 2027-02-16",
    "      solutions: 2027-02-24", "---", "Welcome.", ""].join("\n"));
}

exports.run = async () => {
  makeCourse();
  api = await vscode.extensions.getExtension("johnfmaddox.kilojoule-instructor")?.activate();
  const lines = [];
  let failed = 0;
  const only = new RegExp(process.env.KJ_TEST_ONLY || "");
  for (const { name, run } of tests.filter((t) => only.test(t.name))) {
    const start = Date.now();
    try {
      await run();
      lines.push(`ok    ${name} (${((Date.now() - start) / 1000).toFixed(1)} s)`);
    } catch (error) {
      failed += 1;
      lines.push(`FAIL  ${name}\n${error instanceof Error ? error.stack : error}`);
    }
    fs.writeFileSync(path.join(folder, "results.txt"), lines.join("\n") + "\n");
  }
  await vscode.commands.executeCommand("workbench.action.closeAllEditors").then(() => {}, () => {});
  if (failed) throw new Error(`${failed} of ${tests.length} failed`);
};
