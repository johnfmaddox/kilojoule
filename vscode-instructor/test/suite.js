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
      cell("markdown", "## Given"), cell("code", `%%kilojoule\n${given}`),
      cell("markdown", "## Find\n(a) twice the speed"), cell("markdown", "## Solution"),
      cell("markdown", "### (a) Twice the speed"), cell("code", "%%kilojoule\nV_2 = 2*V  #[4 find]"),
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

const work = path.join(folder, "records", "Homework 1"); // apart from the course

test("grading starts from an assignment, in a folder of its own", async () => {
  await openText(path.join(course, "Homework", "Homework 1.md"));
  await vscode.commands.executeCommand("kilojoule-instructor.grade.open");
  const { view } = api.grade;
  assert.deepStrictEqual(view.groups, []);
  fs.mkdirSync(work, { recursive: true });
  fs.writeFileSync(path.join(work, "Roster.csv"), "name\n\"Doe, Jane\"\n\"Roe, Rick\"\n");
  await answering("showOpenDialog", [[vscode.Uri.file(path.join(course, "Homework", "Homework 1.md"))], [vscode.Uri.file(work)]],
    () => vscode.commands.executeCommand("kilojoule-instructor.grade.start"));
  const file = path.join(work, "grading.toml");
  assert.match(fs.readFileSync(file, "utf8"), /^assignment = "..\/..\/me 999\/Homework\/Homework 1.md"\r?\nstudents = "Roster.csv"/m);
  await until(() => vscode.window.activeTextEditor?.document.uri.fsPath.endsWith("grading.toml"), "the grading file");
  await group(view, "Homework 1");
  assert.deepStrictEqual(view.groups.map((g) => g.label), ["Homework 1", "Get it ready", "Mark", "Give it back"]);
  assert.strictEqual(labeled(await group(view, "Get it ready"), "Check the notebooks").note, "no notebooks yet");
});

test("notebooks are checked and the score sheet made, a step at a time", async () => {
  const { view } = api.grade;
  // one who answered right, and one who didn't
  const source = JSON.parse(fs.readFileSync(fin, "utf8"));
  for (const [name, code] of [["Doe, Jane", "%%kilojoule\nV_2 = 2*V"], ["Roe, Rick", "%%kilojoule\nV_2 = 3*V"]]) {
    fs.mkdirSync(path.join(work, "Submissions", name), { recursive: true });
    source.cells[7].source = code;
    fs.writeFileSync(path.join(work, "Submissions", name, "Fin-123.ipynb"), JSON.stringify(source));
  }
  // the solution was built without being run, so its answer has no value yet
  fs.appendFileSync(path.join(path.dirname(fin), "Instructor", "Fin-Answers.toml"), "value.V_2 = \"30 m/s\"\n");
  await view.refresh();
  let g = await group(view, "Get it ready");
  assert.deepStrictEqual(steps(g).slice(0, 2), [["Check the notebooks", "todo"], ["Make the score sheet", "todo"]]); // no scans, so nothing to sort
  for (const label of ["Check the notebooks", "Make the score sheet", "Score correct answers"]) {
    g = await group(view, "Get it ready", (g) => labeled(g, label));
    assert.strictEqual(await view.run(labeled(g, label)), true, label);
  }
  g = await group(view, "Get it ready", (g) => /done|look/.test(labeled(g, "Score correct answers").state));
  assert.match(labeled(g, "Open…").note, /Checks.*Scores\.xlsx/);
  assert.match(fs.readFileSync(path.join(work, "Checks", "summary.csv"), "utf8"), /Doe, Jane/);
  const mark = await group(view, "Mark");
  assert.strictEqual(labeled(mark, "Enter the scores").note, "P1: 1 of 2"); // hers is all scored
  assert.strictEqual(labeled(mark, "Mark the packets").note, "needs the packets");
  assert.strictEqual(view.failed.size, 0);
  await hold("grade");
});

test("files done by hand are opened in their own programs", async () => {
  const { view } = api.grade;
  const step = labeled(await group(view, "Mark"), "Enter the scores");
  const [[offered]] = await answering("showQuickPick", [undefined], () => view.run(step));
  assert.deepStrictEqual(offered.map((f) => f.label).slice(0, 2), ["Scores.xlsx", "Codes.csv"]);
});

test("numbered copies get their names from the class list, and Run all waits for them", async () => {
  const { view } = api.grade;
  const map = path.join(course, "Homework", "Homework 1-Worksheet.json");
  const kept = fs.existsSync(map) ? fs.readFileSync(map, "utf8") : undefined;
  fs.writeFileSync(map, JSON.stringify({ ...JSON.parse(kept ?? "{}"), copies: ["11254", "23944"] }));
  fs.mkdirSync(path.join(work, "Sorted"), { recursive: true });
  const covers = path.join(work, "Sorted", "covers.csv");
  fs.writeFileSync(covers, "copy,name\n11254,\n23944,\n");
  try {
    await view.refresh();
    let g = await group(view, "Get it ready", (g) => labeled(g, "Type in the names…"));
    assert.strictEqual(labeled(g, "Type in the names…").note, "0 of 2");
    // one is given, then Esc
    const asked = await answering("showQuickPick", ["Roe, Rick", undefined], () => view.run(labeled(g, "Type in the names…")));
    assert.match(asked[0][1].title, /copy 11254's cover \(1 of 2\)/);
    assert.deepStrictEqual(asked.map(([names]) => names.length), [1, 1]); // the list is shortened as names are given
    assert.match(fs.readFileSync(covers, "utf8"), /11254,"Roe, Rick"\r?\n23944,\r?\n/);
    g = await group(view, "Get it ready", (g) => labeled(g, "Type in the names…")?.note === "1 of 2");
    await answering("showQuickPick", ["Doe, Jane"], () => view.run(labeled(g, "Type in the names…")));
    g = await group(view, "Get it ready", (g) => labeled(g, "Type in the names")?.state === "done");
  } finally {
    if (kept === undefined) fs.rmSync(map);
    else fs.writeFileSync(map, kept);
    fs.rmSync(path.join(work, "Sorted"), { recursive: true });
  }
});

test("a mistake in the grading file is underlined, and listed in place of the steps", async () => {
  const { view } = api.grade;
  const file = path.join(work, "grading.toml");
  const text = fs.readFileSync(file, "utf8");
  try {
    fs.writeFileSync(file, text.replace("Homework 1.md", "Homework 2.md"));
    const editor = await openText(file);
    await view.refresh(true);
    const g = await group(view, "Homework 1", (g) => g.steps.some((s) => s.state === "problem"));
    assert.strictEqual(view.groups.length, 1);
    assert.match(g.steps[1].note, /Homework 2\.md doesn't exist/);
    await until(() => vscode.languages.getDiagnostics(editor.document.uri).length, "the mistake to be marked", 60);
  } finally {
    fs.writeFileSync(file, text);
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
