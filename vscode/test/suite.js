// @ts-check
// Tests run inside VS Code (tools/test_vscode.py): the real notebook
// editor, the real pages, and the kiloJoule in this repository
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vscode = require("vscode");

const folder = /** @type {string} */ (process.env.KJ_TEST_FOLDER);
const tests = [];
const test = (name, run) => tests.push({ name, run });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Wait until `check` gives something @template T @param {() => T | Promise<T>} check @returns {Promise<NonNullable<T>>} */
async function until(check, what, seconds = 30) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(50)) {
    const got = await check();
    if (got) return /** @type {any} */ (got);
  }
  throw new Error(`waited ${seconds} s for ${what}`);
}

/** @param {string} name @param {string[]} cells */
async function open(name, cells) {
  const file = path.join(folder, name);
  fs.writeFileSync(file, JSON.stringify({ nbformat: 4, nbformat_minor: 5, metadata: { language_info: { name: "python" } },
    cells: cells.map((source, i) => ({ cell_type: "code", id: `c${i}`, metadata: {}, execution_count: null, outputs: [], source })) }));
  const notebook = await vscode.workspace.openNotebookDocument(vscode.Uri.file(file));
  const editor = await vscode.window.showNotebookDocument(notebook);
  await until(() => vscode.window.activeNotebookEditor === editor, "the notebook");
  return editor;
}

/** A page that keeps what it's told, to ask as the real one does */
function page(view) {
  const told = [];
  const webview = { postMessage: (m) => void told.push(m) };
  return { told, ask: (message) => view.receive(webview, message), last: (type) => told.filter((m) => m.type === type).at(-1) };
}

/** With `--hold place`, wait there to be looked at, until a file named go is in the folder @param {string} place */
async function hold(place) {
  if (process.env.KJ_TEST_HOLD === place) await until(() => fs.existsSync(path.join(folder, "go")), "the pages to be looked at", 900);
}

const SETUP = "import kilojoule as kj\nfrom kilojoule.symbols import *\nkj.setup(profile='test')";
/** A cell's text (its lines end as Windows's do there) */
const textOf = (editor, index) => editor.notebook.cellAt(index).document.getText().replaceAll("\r\n", "\n");
const HILPERT = { id: "heat_transfer.hilpert", target: null, options: {}, comments: false };
let api;

test("the view starts kiloJoule and shows its formulas", async () => {
  await open("a.ipynb", [SETUP, ""]);
  await vscode.commands.executeCommand("kilojoule.formulas.open");
  const now = await until(() => api.session.now, "kiloJoule", 90);
  assert.deepStrictEqual(now.messages, []);
  assert.strictEqual(now.needsSetup, false);
  const p = page(api.formulas);
  await p.ask({ type: "find", asked: 1, state: { text: "hilpert" } });
  assert.ok(p.last("found").formulas.some((f) => f.id === "heat_transfer.hilpert"));
});

test("a formula's math and figures are drawn, citing the profile's textbook", async () => {
  const p = page(api.formulas);
  await p.ask({ type: "show", asked: 1, id: "heat_transfer.hilpert" });
  const formula = p.last("shown").item;
  assert.match(formula.head, /class="katex/);
  assert.doesNotMatch(formula.head + formula.tail, /katex-error|\$\$/);
  assert.match(formula.tail, /Bergman/);
  assert.match(formula.figures[0].src, /^data:image/);
});

test("a formula's Docs link opens in the browser, or beside the notebook if asked", async () => {
  const p = page(api.formulas);
  await p.ask({ type: "show", asked: 1, id: "heat_transfer.hilpert" });
  assert.match(p.last("shown").item.docs, /^https?:.*\/formulas\/heat_transfer-external-convection\.html#formula-heat-transfer-hilpert$/);
  // a page nothing answers for, so the test reaches nothing outside
  const docs = "http://localhost:9/formulas/heat_transfer.html";
  const config = vscode.workspace.getConfiguration("kilojoule");
  const tabs = () => vscode.window.tabGroups.all.flatMap((g) => g.tabs);
  const had = new Set(tabs());
  const beside = vscode.window.tabGroups.activeTabGroup; // the notebook's
  const added = () => tabs().filter((t) => !had.has(t));
  const browsed = [];
  api.formulas.browse = async (uri) => browsed.push(uri.toString(true)) > 0; // in place of the browser
  try {
    await p.ask({ type: "open", href: `${docs}#formula-heat-transfer-hilpert`, docs: true });
    assert.deepStrictEqual(browsed, [`${docs}#formula-heat-transfer-hilpert`]);
    assert.strictEqual(added().length, 0);
    await config.update("docs.inEditor", true, vscode.ConfigurationTarget.Global);
    await p.ask({ type: "open", href: "http://localhost:9/a-source", docs: false }); // only the docs' pages
    assert.strictEqual(browsed.length, 2);
    await p.ask({ type: "open", href: `${docs}#formula-heat-transfer-hilpert`, docs: true });
    const [tab] = await until(() => added().length === 1 && added(), "the docs' tab");
    assert.ok(beside.tabs.some((t) => /a\.ipynb/.test(t.label)));
    assert.notStrictEqual(tab.group.viewColumn, beside.viewColumn);
    // another formula of the page: the same tab
    await p.ask({ type: "open", href: `${docs}#formula-heat-transfer-churchill-bernstein`, docs: true });
    await sleep(1500);
    assert.strictEqual(added().length, 1);
    assert.strictEqual(browsed.length, 2);
  } finally {
    delete api.formulas.browse;
    await config.update("docs.inEditor", undefined, vscode.ConfigurationTarget.Global);
    await vscode.window.tabGroups.close(added());
  }
});

test("every formula's math is drawn without an error", async () => {
  const { formulas } = await api.kilojoule.ask("formulas.find", {});
  const wrong = [];
  for (const { id } of formulas) {
    const f = await api.formulas.show(id);
    const drawn = [f.head, f.tail, ...f.figures.map((g) => g.caption)].join("\n");
    const error = /katex-error|ParseError[^<]{0,120}|\$\$/.exec(drawn);
    if (error) wrong.push(`${id}: ${error[0]}`);
  }
  assert.deepStrictEqual(wrong, []);
});

test("a call goes in a new cell below, its arguments ready to fill in", async () => {
  const editor = await open("b.ipynb", [SETUP, "x = 1"]);
  editor.selections = [new vscode.NotebookRange(0, 1)];
  await page(api.formulas).ask({ type: "insert", where: "cell", call: HILPERT, magic: true });
  const text = () => textOf(editor, 1);
  assert.strictEqual(editor.notebook.cellCount, 3);
  assert.match(text(), /^%%kilojoule\nNubar_D = kj\.formulas\.hilpert\(Re_D=Re_D, Pr=Pr\)$/m);
  // the first stop is the name assigned; Tab goes on to the first argument
  await vscode.commands.executeCommand("type", { text: "Nu" });
  await vscode.commands.executeCommand("jumpToNextSnippetPlaceholder");
  await vscode.commands.executeCommand("type", { text: "Re" });
  assert.match(text(), /^Nu = kj\.formulas\.hilpert\(Re_D=Re, Pr=Pr\)$/m);
  await editor.notebook.save();
  const saved = JSON.parse(fs.readFileSync(editor.notebook.uri.fsPath, "utf8")).cells[1];
  assert.strictEqual([saved.source].flat().join(""), text());
});

test("an empty cell that's selected is used", async () => {
  const editor = await open("c.ipynb", [SETUP, ""]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await page(api.formulas).ask({ type: "insert", where: "cell", call: HILPERT, magic: false });
  assert.strictEqual(editor.notebook.cellCount, 2);
  assert.match(textOf(editor, 1), /^Nubar_D = /);
});

test("a call goes at the cursor, after another view took the focus", async () => {
  const editor = await open("d.ipynb", [SETUP, "%%kilojoule\nh = "]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await vscode.commands.executeCommand("notebook.cell.edit");
  const text = await until(() => vscode.window.activeTextEditor?.document === editor.notebook.cellAt(1).document
    && vscode.window.activeTextEditor, "the cell's editor");
  text.selection = new vscode.Selection(1, 4, 1, 4);
  await vscode.commands.executeCommand("kilojoule.formulas.open");
  await sleep(500);
  await page(api.formulas).ask({ type: "insert", where: "cursor", call: HILPERT, magic: true });
  assert.strictEqual(textOf(editor, 1), "%%kilojoule\nh = Nubar_D = kj.formulas.hilpert(Re_D=Re_D, Pr=Pr)");
});

test("a notebook that doesn't import kiloJoule is offered the setup cell", async () => {
  const editor = await open("e.ipynb", ["x = 1"]);
  await until(() => api.session.now?.needsSetup, "the offer");
  editor.selections = [new vscode.NotebookRange(0, 0)];
  await vscode.commands.executeCommand("kilojoule.insertSetup");
  assert.match(textOf(editor, 0), /^import kilojoule as kj\n[^]*kj\.setup\("heat transfer"\)$/);
  await until(() => api.session.now && !api.session.now.needsSetup, "the setup cell to be seen");
});

test("a Python file takes a call at its cursor", async () => {
  const file = path.join(folder, "f.py");
  fs.writeFileSync(file, "from kilojoule import *\n");
  const editor = await vscode.window.showTextDocument(vscode.Uri.file(file));
  editor.selection = new vscode.Selection(1, 0, 1, 0);
  await until(() => api.target.uri?.fsPath.endsWith("f.py"), "the file");
  await until(async () => (await api.kilojoule.ask("formulas.call", HILPERT)).text.includes("= formulas."), "its import");
  await page(api.formulas).ask({ type: "insert", where: "cell", call: HILPERT, magic: true });
  assert.strictEqual(editor.document.getText().replaceAll("\r\n", "\n"), "from kilojoule import *\nNubar_D = formulas.hilpert(Re_D=Re_D, Pr=Pr)");
});

test("the formulas open in a window, and insert into the notebook from there", async () => {
  const editor = await open("g.ipynb", [SETUP]);
  await vscode.commands.executeCommand("kilojoule.formulas.openWindow");
  assert.ok(api.formulas.panel);
  await sleep(1500);
  await page(api.formulas).ask({ type: "insert", where: "cell", call: HILPERT, magic: true });
  assert.strictEqual(editor.notebook.cellCount, 2);
  assert.match(textOf(editor, 1), /hilpert/);
  if (process.env.KJ_TEST_HOLD === "pages") {
    await vscode.commands.executeCommand("kilojoule.snippets.open");
    await vscode.commands.executeCommand("kilojoule.snippets.openWindow");
  }
  await hold("pages");
  api.formulas.panel.dispose();
});

test("a notebook hidden for a moment is still the one in use", async () => {
  const editor = await open("g2.ipynb", [SETUP]);
  await vscode.commands.executeCommand("kilojoule.snippets.open"); // so another page takes the focus, not the notebook
  const other = vscode.window.createWebviewPanel("test", "Test", vscode.ViewColumn.Active);
  await until(() => !api.target.notebook, "the notebook to be hidden");
  await vscode.commands.executeCommand("workbench.action.moveEditorToNewWindow");
  await until(() => api.target.notebook?.notebook === editor.notebook, "the notebook again");
  other.dispose();
});

test("every snippet's page is drawn without an error", async () => {
  await open("s1.ipynb", [SETUP]);
  const p = page(api.snippets);
  await p.ask({ type: "find", asked: 1, state: { text: "" } });
  const { snippets, total, messages } = p.last("found");
  assert.strictEqual(snippets.length, total);
  assert.deepStrictEqual(messages, []);
  const wrong = [];
  for (const { id } of snippets) {
    const s = await api.snippets.show(id);
    const error = /katex-error|ParseError[^<]{0,120}|\$|\\begin\{/.exec([s.head, s.output].join("\n").replace(/<annotation[^]*?<\/annotation>|src="[^"]*"/g, ""));
    if (error) wrong.push(`${id}: ${error[0]}`);
    if (!s.picture && !s.output) wrong.push(`${id}: nothing it gives`);
    if (!/<code/.test(s.code)) wrong.push(`${id}: no code`);
  }
  assert.deepStrictEqual(wrong, []);
});

test("a snippet goes in a new cell, with the imports the notebook doesn't have", async () => {
  const editor = await open("s2.ipynb", [SETUP]);
  editor.selections = [new vscode.NotebookRange(0, 1)];
  const p = page(api.snippets);
  await p.ask({ type: "insert", where: "cell", id: "line_plot", example: false });
  assert.strictEqual(editor.notebook.cellCount, 2);
  assert.match(textOf(editor, 1), /^import matplotlib\.pyplot as plt\n/);
  // a name used twice is filled in once
  await vscode.commands.executeCommand("type", { text: "time" });
  await vscode.commands.executeCommand("jumpToNextSnippetPlaceholder");
  await vscode.commands.executeCommand("type", { text: "min" });
  assert.match(textOf(editor, 1), /ax\.plot\(time\.to\('min'\)[^]*\(min\)'\)/);
  await p.ask({ type: "insert", where: "cell", id: "line_plot", example: false });
  assert.doesNotMatch(textOf(editor, 2), /import matplotlib/);
});

test("its example data goes in a cell above it", async () => {
  const editor = await open("s3.ipynb", [SETUP, ""]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await page(api.snippets).ask({ type: "insert", where: "cell", id: "integrate", example: true });
  assert.strictEqual(editor.notebook.cellCount, 3);
  assert.match(textOf(editor, 1), /^Qdot_0 = /);
  assert.match(textOf(editor, 2), /^%%kilojoule\nt = kj\.Variable\('min'\)\n/);
});

test("among other code it's one piece, with no %%kilojoule line", async () => {
  const editor = await open("s4.ipynb", [SETUP, "%%kilojoule\n"]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await vscode.commands.executeCommand("notebook.cell.edit");
  const text = await until(() => vscode.window.activeTextEditor?.document === editor.notebook.cellAt(1).document
    && vscode.window.activeTextEditor, "the cell's editor");
  text.selection = new vscode.Selection(1, 0, 1, 0);
  await page(api.snippets).ask({ type: "insert", where: "cursor", id: "integrate", example: false });
  assert.match(textOf(editor, 1), /^%%kilojoule\nt = kj\.Variable\('min'\)\n/);
});

test("a course's own snippet is listed", async () => {
  fs.mkdirSync(path.join(folder, "snippets"));
  fs.writeFileSync(path.join(folder, "snippets", "report_plot.toml"), 'name = "Report plot"\ncategory = "Plots"\ncode = "x = ${1:1}"\n');
  try {
    const p = page(api.snippets);
    await p.ask({ type: "find", asked: 1, state: { text: "report" } });
    assert.deepStrictEqual(p.last("found").snippets.map((s) => [s.id, s.own]), [["report_plot", true]]);
  } finally {
    fs.rmSync(path.join(folder, "snippets"), { recursive: true });
  }
});

// ------------------------------------------------------------- figures

test("every figure part's page is drawn, with its picture in the list", async () => {
  await open("p1.ipynb", [SETUP]);
  await vscode.commands.executeCommand("kilojoule.figures.open");
  const p = page(api.figures);
  await p.ask({ type: "find", asked: 1, state: { text: "" } });
  const { figures, total } = p.last("found");
  assert.strictEqual(figures.length, total);
  const wrong = [];
  for (const { id, picture } of figures) {
    const s = await api.figures.show(id);
    if (!picture.startsWith("data:image/png") || !/<code/.test(s.code) || !/<h2/.test(s.head)) wrong.push(id);
  }
  assert.deepStrictEqual(wrong, []);
});

test("a part goes in a new cell as a figure of its own", async () => {
  const editor = await open("p2.ipynb", [SETUP]);
  editor.selections = [new vscode.NotebookRange(0, 1)];
  const p = page(api.figures);
  await p.ask({ type: "insert", where: "cell", id: "tube" });
  assert.strictEqual(editor.notebook.cellCount, 2);
  assert.match(textOf(editor, 1), /^fs = kj\.figures\nfs\.use_style\(\)\n\nfig, ax = fs\.canvas\(3, 3\)\nfs\.tube\(ax, /);
  await p.ask({ type: "insert", where: "cell", id: "metal" });
  assert.match(textOf(editor, 2), /^fig, ax = fs\.canvas\(/); // the notebook has the rest now
});

test("at the cursor it's the part alone, indented as the figure is", async () => {
  const editor = await open("p3.ipynb", [SETUP, "from kilojoule.schemdraw import thermo\nwith kj.figures.drawing() as d:\n    "]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await vscode.commands.executeCommand("notebook.cell.edit");
  const text = await until(() => vscode.window.activeTextEditor?.document === editor.notebook.cellAt(1).document
    && vscode.window.activeTextEditor, "the cell's editor");
  text.selection = new vscode.Selection(2, 4, 2, 4);
  await page(api.figures).ask({ type: "insert", where: "cursor", id: "turbine" });
  assert.match(textOf(editor, 1), /as d:\n    turbine = d\.add\(thermo\.Turbine\(\)[^\n]*\)$/);
  assert.match(await api.figures.copy({ id: "tube" }), /^kj\.figures\.tube\(ax, /);
  if (process.env.KJ_TEST_HOLD === "figures") {
    await vscode.commands.executeCommand("kilojoule.figures.open");
    await vscode.commands.executeCommand("kilojoule.figures.openTab");
  }
  await hold("figures");
});

// ---------------------------------------------------------- properties

test("a substance is found, its page drawn, and a state of it looked up in the view", async () => {
  await open("q1.ipynb", [SETUP]);
  await vscode.commands.executeCommand("kilojoule.properties.open");
  const p = page(api.properties);
  await p.ask({ type: "find", asked: 1, state: { text: "water", kind: "" } });
  const found = p.last("found");
  assert.deepStrictEqual(found.properties.map((x) => x.name), ["water", "heavy water", "humid air"]);
  assert.deepStrictEqual(found.kinds.filter((k) => k.count).map((k) => [k.id, k.count]), [["fluid", 2], ["humid air", 1]]);
  const water = found.properties[0].id;
  await p.ask({ type: "show", asked: 1, id: water });
  const shown = p.last("shown").item;
  assert.match(shown.head, /<h2[^>]*>water/);
  assert.match(shown.tail, /kj\.realfluid\.Properties/);
  assert.deepStrictEqual(shown.models.map((m) => m.id), ["realfluid", "idealgas"]);
  const given = [{ name: "temperature", value: "100", units: "degC" }, { name: "quality", value: "1", units: "" }];
  await p.ask({ type: "ask", what: "state", asked: 7, id: water, model: "realfluid", given });
  const answered = p.last("answered");
  assert.strictEqual(answered.asked, 7);
  assert.strictEqual(answered.result.rows.find((r) => r.name === "specific_enthalpy").text, "2.6756e+06 J/kg"); // in the profile's units
  assert.match(answered.result.source, /<li[ >]/); // its sources, drawn
  // a state that can't be: said where it was asked, not as a failure of the view
  await p.ask({ type: "ask", what: "state", asked: 8, id: water, model: "realfluid", given: [{ name: "temperature", value: "100", units: "kPa" }, given[1]] });
  assert.match(p.last("answered").result.message, /aren't units of temperature/);
  assert.strictEqual(p.last("failed"), undefined);
});

test("a compressible flow calculator gives a gas table's row, and the code that finds it", async () => {
  await open("q1.ipynb", [SETUP]);
  await vscode.commands.executeCommand("kilojoule.properties.open");
  const p = page(api.properties);
  await p.ask({ type: "find", asked: 1, state: { text: "normal shock", kind: "" } });
  const shock = p.last("found").properties[0];
  assert.deepStrictEqual([shock.name, shock.kind], ["Normal shock", "Compressible flow"]);
  await p.ask({ type: "show", asked: 1, id: shock.id });
  const shown = p.last("shown").item;
  // the form's own words, and a value to start from
  assert.strictEqual(shown.labels.button, "Calculate");
  assert.deepStrictEqual(shown.forms.normal_shock.values, { Mach_number_ahead: "2" });
  const given = [{ name: "heat_capacity_ratio", value: "1.4", units: "" }, { name: "pressure_ratio", value: "4.5", units: "" }];
  await p.ask({ type: "ask", what: "state", asked: 3, id: shock.id, model: "normal_shock", given });
  const rows = Object.fromEntries(p.last("answered").result.rows.map((r) => [r.name, r.text]));
  assert.deepStrictEqual([rows.Mach_number_ahead, rows.Mach_number_behind], ["2", "0.57735"]);
  assert.strictEqual(await api.properties.copy({ id: shock.id, model: "normal_shock", what: "lookup", given, find: "temperature_ratio", magic: true }),
    "gamma = 1.4\np_ratio = 4.5\nMa_1 = 2   # found from the pressure behind over pressure ahead\nshock = kj.compressible.NormalShock(gamma, Ma=Ma_1)\nT_ratio = shock.T_ratio");
});

test("its properties are loaded in a new cell, and a lookup goes in with the state typed in the view", async () => {
  const editor = await open("q2.ipynb", [SETUP]);
  editor.selections = [new vscode.NotebookRange(0, 1)];
  const p = page(api.properties);
  await p.ask({ type: "find", asked: 1, state: { text: "R134a", kind: "" } });
  const id = p.last("found").properties[0].id;
  await p.ask({ type: "insert", where: "cell", id, model: "realfluid", what: "load", given: [], find: "specific_enthalpy", magic: true });
  assert.strictEqual(textOf(editor, 1), 'r134a = kj.realfluid.Properties("R134a")');
  const given = [{ name: "temperature", value: "-10", units: "degC" }, { name: "quality", value: "1", units: "" }];
  await p.ask({ type: "insert", where: "cell", id, model: "realfluid", what: "lookup", given, find: "specific_enthalpy", magic: true });
  assert.strictEqual(textOf(editor, 2), '%%kilojoule\nT_1 = Quantity(-10, "degC")\nx_1 = 1\nh_1 = r134a.specific_enthalpy(temperature=T_1, quality=x_1)');
  assert.strictEqual(await api.properties.copy({ id, model: "realfluid", what: "lookup", given, find: "specific_entropy", magic: true }),
    'T_1 = Quantity(-10, "degC")\nx_1 = 1\ns_1 = r134a.specific_entropy(temperature=T_1, quality=x_1)');
  // humid air: two of its properties at a pressure, which the lookup gives with them
  await p.ask({ type: "show", asked: 2, id: "humidair" });
  assert.deepStrictEqual(p.last("shown").item.forms.humidair.fixed, [{ name: "pressure", words: "pressure", value: "1", units: "atm" }]);
  const humid = [{ name: "pressure", value: "80", units: "kPa" }, { name: "temperature", value: "25", units: "degC" }, { name: "relative_humidity", value: "0.5", units: "" }];
  await p.ask({ type: "ask", what: "state", asked: 9, id: "humidair", model: "humidair", given: humid });
  assert.match(p.last("answered").result.rows.find((r) => r.name === "humidity_ratio").text, /^0\.012617 /);
  assert.strictEqual(await api.properties.copy({ id: "humidair", model: "humidair", what: "lookup", given: humid, find: "humidity_ratio", magic: true }),
    'p_1 = Quantity(80, "kPa")\nT_1 = Quantity(25, "degC")\nphi_1 = 0.5\nomega_1 = humid_air.humidity_ratio(temperature=T_1, relative_humidity=phi_1, pressure=p_1)');
  await hold("properties");
});

// --------------------------------------------------------------- plots

test("a plot is listed, drawn in the view from what's typed, and written into the notebook", async () => {
  const editor = await open("r1.ipynb", [SETUP, "water = kj.realfluid.Properties('Water')"]);
  editor.selections = [new vscode.NotebookRange(1, 2)];
  await vscode.commands.executeCommand("kilojoule.plots.open");
  const p = page(api.plots);
  await p.ask({ type: "find", asked: 1, state: { text: "" } });
  const { plots, total } = p.last("found");
  assert.strictEqual(plots.length, total);
  assert.deepStrictEqual(plots.slice(0, 8).map((x) => x.id), ["Ts", "pv", "ph", "hs", "Tv", "pT", "psychrometric", "curve"]);
  assert.ok(plots.some((x) => x.id === "snippet:line_plot"));
  await p.ask({ type: "show", asked: 1, id: "Ts" });
  const shown = p.last("shown").item;
  assert.deepStrictEqual(shown.fields.map((f) => f.name), ["fluid", "states"]);
  assert.ok(shown.draws && /<h2[^>]*>T-s diagram/.test(shown.head) && /Ts_diagram/.test(shown.tail));
  await p.ask({ type: "ask", what: "draw", asked: 4, id: "curve", values: { substance: "copper", property: "thermal_conductivity" } });
  assert.match(p.last("answered").result.picture, /^data:image\/png;base64,/);
  // states: this Python has no states table to mark them from, and says so
  await p.ask({ type: "ask", what: "draw", asked: 5, id: "Ts", values: { fluid: "water", states: "1, 2" } });
  assert.match(p.last("answered").result.picture, /^data:image\/png/);
  assert.strictEqual(p.last("answered").result.message, "The states are marked when the notebook draws it.");
  await p.ask({ type: "ask", what: "draw", asked: 6, id: "Ts", values: { fluid: "unobtainium" } });
  assert.match(p.last("answered").result.message, /no fluid named 'unobtainium'/);
  // the notebook loads water already: the diagram alone, with its states
  await p.ask({ type: "insert", where: "cell", id: "Ts", values: { fluid: "water", states: "1, 2" }, example: false });
  assert.strictEqual(textOf(editor, 2), "Ts = water.Ts_diagram()\nfor i in [1, 2]:\n    Ts.plot_state(kj.states[i])");
  // one of the snippets', as the Snippets view gives it
  await p.ask({ type: "show", asked: 2, id: "snippet:line_plot" });
  assert.ok(p.last("shown").item.example && !p.last("shown").item.draws && /^data:image/.test(p.last("shown").item.picture));
  assert.strictEqual(await api.plots.copy({ id: "snippet:line_plot", values: {}, example: false }),
    await api.snippets.copy({ id: "line_plot", example: false }));
  await hold("plots");
});

// ------------------------------------------------------------ homework

/** A step as the view shows it now */
const shown = (id) => {
  const step = api.homework.view.step(id);
  return step && [step.state, step.note];
};

test("the Homework view checks a notebook in a terminal", async () => {
  await open("hw.ipynb", [SETUP, "Q = 5.0\nm = 3.0"]);
  await vscode.commands.executeCommand("kilojoule.homework.open");
  await until(() => api.homework.view.groups[0]?.label === "hw" && shown("check"), "the notebook's steps", 60);
  assert.deepStrictEqual(api.homework.view.groups.map((g) => g.label), ["hw"]);
  assert.deepStrictEqual([shown("check"), shown("export")], [["todo", ""], ["todo", ""]]);
  assert.strictEqual(await vscode.commands.executeCommand("kilojoule.homework.run", api.homework.view.step("check")), true);
  assert.deepStrictEqual(shown("check"), ["look", "1 of 2 right"]);
  assert.ok(vscode.window.terminals.some((t) => /Check my answers/.test(t.name)));
  assert.ok(!fs.existsSync(path.join(folder, "Submission")));
});

test("a change puts its check out of date, and Run all makes the files", async () => {
  const editor = await open("hw2.ipynb", [SETUP, "Q = 5.0\nm = 3.0"]);
  const view = api.homework.view;
  await until(() => view.groups[0]?.label === "hw2" && shown("check"), "the notebook's steps");
  await view.run(view.step("check"));
  const cell = editor.notebook.cellAt(1).document;
  const edit = new vscode.WorkspaceEdit();
  edit.replace(cell.uri, new vscode.Range(0, 0, cell.lineCount, 0), "Q = 5.0\nm = 2.0");
  await vscode.workspace.applyEdit(edit);
  await until(() => shown("check")?.[0] === "stale", "the change to be seen");
  assert.match(shown("check")[1], /^changed since: 1 of 2 right$/);
  await view.runAll(view.groups[0]);
  assert.deepStrictEqual(shown("check"), ["done", "2 of 2 right"]);
  assert.strictEqual(shown("export")[0], "done");
  assert.deepStrictEqual(fs.readdirSync(path.join(folder, "Submission")).sort(), ["hw2.html", "hw2.ipynb"]);
  assert.ok(view.step("open"));
  // it's all done: nothing runs again
  const made = fs.statSync(path.join(folder, "Submission", "hw2.html")).mtimeMs;
  await view.runAll(view.groups[0]);
  assert.strictEqual(fs.statSync(path.join(folder, "Submission", "hw2.html")).mtimeMs, made);
});

test("hand work chosen for a notebook goes in its files, and can be taken out", async () => {
  const view = api.homework.view;
  const pdf = path.join(folder, "pages.pdf");
  fs.writeFileSync(pdf, "%PDF");
  await api.homework.memory.update(`handwork:${api.homework.notebook.uri.fsPath}`, pdf);
  await view.refresh(true);
  assert.strictEqual(view.step("handwork").note, "pages.pdf");
  assert.strictEqual(shown("export")[0], "stale");
  assert.deepStrictEqual((await view.step("export").command()).args.slice(-3), ["hw2.ipynb", "--handwork", pdf]); // in the course's format
  // this one can't be read: the step says it didn't finish
  assert.strictEqual(await view.run(view.step("export")), false);
  assert.match(view.getTreeItem(view.step("export")).description, /didn't finish/);
  await vscode.commands.executeCommand("kilojoule.homework.clear", view.step("handwork"));
  assert.strictEqual(view.step("handwork").clear, undefined);
  assert.doesNotMatch(String(view.getTreeItem(view.step("export")).description), /didn't finish/);
  assert.strictEqual(shown("export")[0], "done");
});

test("one notebook's failure isn't another's", async () => {
  const view = api.homework.view;
  view.failed.set(view.key(view.step("export")), "didn't finish");
  await open("hw3.ipynb", [SETUP]);
  await until(() => view.groups[0]?.label === "hw3", "the other notebook's steps");
  assert.strictEqual(view.getTreeItem(view.step("export")).description, "");
});

test("the course says what to make, unless the user does", async () => {
  const view = api.homework.view;
  const settings = path.join(folder, "kilojoule.toml");
  const before = fs.readFileSync(settings, "utf8");
  const config = vscode.workspace.getConfiguration("kilojoule");
  try {
    fs.writeFileSync(settings, `${before}\n[homework]\nformat = "both"\n`);
    await view.refresh(true);
    assert.match(String(view.step("export").tooltip), /a page and a PDF/);
    await config.update("homework.format", "html", vscode.ConfigurationTarget.Global);
    await view.refresh(true);
    assert.match(String(view.step("export").tooltip), /and a page anyone/);
    assert.deepStrictEqual((await view.step("export").command()).args.slice(-2), ["--format", "html"]);
  } finally {
    fs.writeFileSync(settings, before);
    await config.update("homework.format", undefined, vscode.ConfigurationTarget.Global);
  }
});

test("a program that can't be started is said, and doesn't hold up the view", async () => {
  const view = api.homework.view;
  const missing = { id: "missing", label: "Missing", command: async () => ({ program: path.join(folder, "nowhere.exe"), args: [], cwd: folder }) };
  assert.strictEqual(await view.run(missing), false);
  assert.ok([...view.failed.keys()].some((key) => key.endsWith("/missing")));
  assert.strictEqual(view.running, undefined);
});

test("a course folder has its own steps", async () => {
  const course = path.join(folder, "me 325");
  fs.mkdirSync(path.join(course, ".git"), { recursive: true });
  fs.writeFileSync(path.join(course, "pyproject.toml"), '[project]\nname = "me325"\ndependencies = [\n    "kilojoule>=0.7",  # it\n]\n');
  const work = path.join(course, "Homework 3");
  for (const name of ["Fin", "Rod"]) fs.mkdirSync(path.join(work, name, "Student"), { recursive: true });
  fs.writeFileSync(path.join(work, "Homework 3-Worksheet.pdf"), "%PDF");
  fs.writeFileSync(path.join(course, "kilojoule.toml"), '[homework.pages]\n"Homework 3" = "https://canvas.example.edu/courses/1/assignments/3"\n');
  fs.copyFileSync(path.join(folder, "hw.ipynb"), path.join(work, "Rod", "Student", "Rod.ipynb"));
  await open(path.join("me 325", "Homework 3", "Fin", "Student", "Fin.ipynb"), [SETUP]);
  const view = api.homework.view;
  await until(() => view.groups[0]?.id === "course", "the course's steps");
  assert.deepStrictEqual(view.groups.map((g) => [g.label, g.note, g.steps.map((s) => s.label)]), [
    ["Course files", "me 325", ["Set up the software", "Get the latest files"]],
    ["Fin", "", ["Check my answers", "Add hand work…", "Make the files to turn in"]],
    ["The whole assignment", "Homework 3", ["Add hand work…", "Make the files for every problem"]]]);
  assert.strictEqual(view.step("update").state, "todo");
  if (view.step("setup").state !== "problem") assert.strictEqual(view.step("setup").state, "todo"); // problem: no uv here
  await view.runAll(view.groups[2]);
  assert.deepStrictEqual(fs.readdirSync(path.join(work, "Submission")).sort(), ["Fin.html", "Fin.ipynb", "Rod.html", "Rod.ipynb"]);
  await until(() => view.step("turn-in-all"), "the step to turn them in");
  assert.strictEqual(view.step("turn-in-all").note, "canvas.example.edu");
  assert.strictEqual(view.step("turn-in"), undefined); // the assignment's files go in together
  await hold("homework");
});

test("the Homework view can be left out", async () => {
  const { tree } = api.homework.view;
  const config = vscode.workspace.getConfiguration("kilojoule");
  await vscode.commands.executeCommand("kilojoule.homework.open");
  await until(() => tree.visible, "the Homework view");
  try {
    await config.update("homework.show", false, vscode.ConfigurationTarget.Global);
    await until(() => !tree.visible, "the Homework view to go");
    await vscode.commands.executeCommand("kilojoule.formulas.open"); // the other views stay
    await until(() => api.formulas.pages.size, "the Formulas view");
  } finally {
    await config.update("homework.show", undefined, vscode.ConfigurationTarget.Global);
  }
  await vscode.commands.executeCommand("kilojoule.homework.open");
  await until(() => tree.visible, "the Homework view, back");
});

// ------------------------------------------------------------ settings

/** Open a settings file with this text @param {string} name @param {string} text */
async function openSettings(name, text) {
  const file = path.join(folder, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
  const document = await vscode.workspace.openTextDocument(vscode.Uri.file(file));
  return vscode.window.showTextDocument(document);
}

/** The editor showing this file, once it's there @param {(document: vscode.TextDocument) => boolean} check */
const showing = (check) => until(() => vscode.window.visibleTextEditors.find((e) => check(e.document)), "the file's editor");

/** The settings groups, once the view shows this notebook @param {string} name */
async function settingsOf(name) {
  const { view } = api.settings;
  await vscode.commands.executeCommand("kilojoule.settings.open");
  await until(() => view.groups[0]?.id === "notebook" && view.groups[0].note === name, "the notebook's settings", 60);
  return view.groups;
}

test("the Settings view shows what a notebook uses and which file it's from", async () => {
  await open("set.ipynb", [SETUP]);
  const groups = await settingsOf("set");
  const file = path.join(folder, "kilojoule.toml");
  assert.deepStrictEqual(groups.map((g) => g.label), ["This notebook", "What calculations show", "Solver and optimizer", "Uncertainty", "work/kilojoule.toml", "No file yet"]);
  const [profile, ...applied] = groups[0].steps;
  assert.deepStrictEqual([profile.label, profile.note], ["Profile test", "from work/kilojoule.toml"]);
  const textbook = applied.find((s) => s.label === "formulas.textbooks");
  assert.match(textbook.note, /bergman7/);
  assert.deepStrictEqual(groups[4].steps.map((s) => s.label), ["Profile test"]);
  await vscode.commands.executeCommand("kilojoule.settings.run", textbook);
  const editor = await showing((d) => d.uri.fsPath.toLowerCase() === file.toLowerCase());
  assert.match(editor.document.lineAt(editor.selection.active.line).text, /^textbook/);
  assert.strictEqual(editor.document.languageId, "toml");
  // its file hides the notebook, which is still the one in use
  await sleep(500);
  assert.strictEqual(api.settings.view.groups[0].note, "set");
});

test("a settings file is checked as it's written", async () => {
  const editor = await openSettings(path.join("cfg", "kilojoule.toml"), "[profiles.b]\nunit = 'kSI'\n");
  const { uri } = editor.document;
  const marks = () => vscode.languages.getDiagnostics(uri).filter((d) => d.source === "kiloJoule");
  await until(() => marks().length, "the mistake to be marked", 60);
  assert.match(marks()[0].message, /Did you mean 'units'/);
  assert.deepStrictEqual([marks()[0].range.start.line, marks()[0].range.end.character], [1, 4]);
  await editor.edit((e) => e.replace(new vscode.Range(1, 0, 1, 4), "units"));
  await until(() => !marks().length, "the mark to go");
});

test("a settings file's keys and values are offered, and explained", async () => {
  const editor = await openSettings(path.join("cfg2", "kilojoule.toml"), "[homework]\n\n[profiles.b.matplotlib]\nfig\n");
  const { document } = editor;
  const offered = async (line, column) => (await vscode.commands.executeCommand(
    "vscode.executeCompletionItemProvider", document.uri, new vscode.Position(line, column))).items;
  const format = (await offered(1, 0)).find((i) => i.label === "format");
  assert.ok(format);
  await editor.insertSnippet(format.insertText, format.range);
  assert.match(document.lineAt(1).text, /^format = "(html|pdf|both)"$/);
  // until this is done, VS Code offers the choice's own values alone
  await vscode.commands.executeCommand("leaveSnippet");
  const dpi = (await offered(3, 3)).find((i) => i.label === "figure.dpi");
  assert.strictEqual(dpi?.insertText.value, '"figure.dpi" = ${1:100.0}', document.getText());
  const hovers = await vscode.commands.executeCommand("vscode.executeHoverProvider", document.uri, new vscode.Position(1, 2));
  assert.match(hovers.flatMap((h) => h.contents.map((c) => c.value)).join(), /pdf/);
  // taking one as a person does
  editor.selection = new vscode.Selection(3, 3, 3, 3);
  await sleep(300);
  await vscode.commands.executeCommand("editor.action.triggerSuggest");
  await sleep(1500);
  await vscode.commands.executeCommand("type", { text: "ure.dpi" });
  await sleep(500);
  await vscode.commands.executeCommand("acceptSelectedSuggestion");
  await until(() => /^"figure\.dpi" = \S/.test(document.lineAt(3).text), `the setting, not ${document.lineAt(3).text}`, 5);
});

test("saving a settings file updates the view", async () => {
  await open("set2.ipynb", [SETUP]);
  await settingsOf("set2");
  const { view } = api.settings;
  const file = path.join(folder, "kilojoule.toml");
  const before = fs.readFileSync(file, "utf8");
  const editor = await vscode.window.showTextDocument(vscode.Uri.file(file));
  try {
    await editor.edit((e) => e.insert(new vscode.Position(editor.document.lineCount, 0), "\n[profiles.test.display]\nsignificant_figures = 3\n\n[display]\n"));
    await editor.document.save();
    // (a refresh under way as the file is saved can have the new file and the old value: the one after it has both)
    await until(() => view.step("option:display.significant_figures")?.note === "3 · profile test", "the setting");
    assert.ok(view.groups[4].steps.some((s) => s.state === "look" && /does nothing here/.test(s.note)));
    assert.ok(view.groups[4].steps.some((s) => s.label === "[display]" && s.note === "does nothing here"));
    await hold("settings");
  } finally {
    await editor.edit((e) => e.replace(new vscode.Range(0, 0, editor.document.lineCount, 0), before));
    await editor.document.save();
  }
  await until(() => view.step("option:display.significant_figures").note === "as its uncertainty allows", "the setting to go");
});

test("a setting is picked from a list and written into the setup() line", async () => {
  const editor = await open("set3.ipynb", ["# first", `${SETUP}  # the course's`]);
  await settingsOf("set3");
  const { settings } = api;
  const step = settings.view.step("option:display.uncertainty");
  assert.strictEqual(step.note, "on results");
  // a click asks which: the one picked, in place of asking
  const { showQuickPick } = vscode.window;
  let offered;
  vscode.window.showQuickPick = async (items) => (offered = items).find((i) => i.label === "Nowhere");
  try {
    await settings.view.run(step);
  } finally {
    vscode.window.showQuickPick = showQuickPick;
  }
  assert.deepStrictEqual([offered[1].label, offered[1].description, offered.length], ["On results", "now", 5]);
  assert.strictEqual(textOf(editor, 1), `${SETUP.slice(0, -1)}, display={"uncertainty": "hide"})  # the course's`);
  await until(() => settings.view.step("option:display.uncertainty").note === "nowhere · setup()", "the pick to be listed");
  // another in the same section, then both out: the line is as it was
  const { document } = settings.target;
  await settings.act({ do: "put", key: "display.numeric", value: "values" }, document);
  assert.match(textOf(editor, 1), /display=\{"uncertainty": "hide", "numeric": "values"\}\)/);
  await hold("options");
  for (const key of ["display.uncertainty", "display.numeric"]) await settings.act({ do: "put", key, value: null }, document);
  assert.strictEqual(textOf(editor, 1), `${SETUP}  # the course's`);
  await settings.view.refresh(true);
  await until(() => settings.view.step("option:display.uncertainty").note === "on results", "the setting to go");
});

test("your own settings file is made, and never written over", async () => {
  await vscode.commands.executeCommand("kilojoule.settings.own");
  const { document } = await showing((d) => d.getText().startsWith("# My kiloJoule"));
  const file = document.uri.fsPath;
  assert.match(file, /config.kilojoule\.toml$/);
  assert.ok(api.settings.view.groups.some((g) => g.label === "My own settings"));
  fs.writeFileSync(file, "# mine\n");
  await vscode.commands.executeCommand("kilojoule.settings.own");
  assert.strictEqual(fs.readFileSync(file, "utf8"), "# mine\n");
  fs.rmSync(file);
});

test("equations are numbered through the notebook, whatever has been drawn", async () => {
  const align = (...rows) => `\\begin{align}\n${rows.join(" \\\\\n")}\n\\end{align}`;
  const shows = (/** @type {any[]} */ ...data) => ({ cell_type: "code", metadata: {}, execution_count: 1, source: "",
    outputs: data.map((d) => ({ output_type: "display_data", metadata: {}, data: d })) });
  const file = path.join(folder, "equations.ipynb");
  fs.writeFileSync(file, JSON.stringify({ nbformat: 4, nbformat_minor: 5, metadata: { language_info: { name: "python" } }, cells: [
    { cell_type: "markdown", metadata: {}, source: align("a &= b") },
    shows({ "text/markdown": `${align("c &= 1", "&= 2")}\n\nand\n\n${align("d &= 3")}` }),
    shows({ "text/markdown": "no equations" }, { "text/html": "<table></table>", "text/latex": align("e &= 4") }),
    shows({ "text/latex": align("f &= 5") }, { "text/markdown": align("d &= 3") }),
    { cell_type: "markdown", metadata: {}, source: align("a &= b") },
  ].map((cell, i) => ({ id: `e${i}`, ...cell })) }));
  const ready = new Promise((resolve) => api.equations.messaging.onDidReceiveMessage(({ message }) => resolve(message)));
  const notebook = await vscode.workspace.openNotebookDocument(vscode.Uri.file(file));
  await vscode.window.showNotebookDocument(notebook);
  assert.deepStrictEqual(await Promise.race([ready, sleep(30000)]), { type: "ready" }); // the notebook's page has the renderer

  // the table is shown, not its LaTeX, and has no numbers
  const pieces = require("../src/equations").pieces(notebook);
  assert.deepStrictEqual(pieces.map((p) => p.text.match(/[a-f](?= &)/g).join("")), ["a", "cd", "f", "d", "a"]);
  assert.deepStrictEqual(pieces.map((p) => typeof p.id), ["undefined", "string", "string", "string", "undefined"]);

  const source = fs.readFileSync(path.join(__dirname, "..", "media", "equations.js"));
  const { numbering, labeled, extend } = await import(`data:text/javascript;base64,${source.toString("base64")}`);
  const count = (text) => text.split("&=").length - 1;
  const scan = (text) => ({ count: count(text), labels: labeled(text).map(({ label, begin, upTo }) => ({ label, index: count(text.slice(0, begin)) + count(upTo) - 1 })) });
  const starts = (shown) => numbering(pieces, shown, scan).elements.map((e) => e.start);
  assert.deepStrictEqual(starts(pieces), [0, 1, 4, 5, 6]);
  const [first, , , repeat, last] = pieces;
  assert.deepStrictEqual(starts([first, last]), [0, 6]); // two alike, from the top down
  assert.deepStrictEqual(starts([repeat]), [5]); // what's above it hasn't been scrolled to
  const run = { id: "new", text: align("g &= 6") };
  assert.deepStrictEqual(starts([first, run]), [0, 1]); // just run, and not in the list yet

  // a labeled equation is counted with the others, and one shown again has the number it had
  const tag = (/** @type {number} */ n, /** @type {string} */ name) => `\\tag{${n}} %kilojoule-label{eq:${name}}`;
  const cell = `${align("a &= 1", `&= 2 ${tag(1, "a")} %kilojoule-note{1}`)}\n\n${align(`b &= 3 ${tag(2, "b")}`)}`;
  const solved = `${align(`b &= 3 ${tag(2, "b")}`)}\n\n${align("c &= 4")}`;
  const list = [{ text: align("z &= 0") }, { id: "1", text: cell }, { id: "2", text: solved }, { id: "3", text: align("d &= 5") }];
  const { numbers, elements } = numbering(list, list, scan);
  assert.deepStrictEqual([...numbers], [["eq:a", 3], ["eq:b", 4]]);
  assert.deepStrictEqual(elements.map((e) => e.start), [0, 1, 4, 5]);
  assert.deepStrictEqual(elements.map((e) => [...e.again]), [[], [], [[0, 4]], []]);
  // on a calculation's first line, with a matrix in it and lines after it, or on its last, as in outputs saved before
  const lines = ["a &= \\begin{bmatrix} 1 \\\\ 2 \\end{bmatrix}", "&= 2", "&= 3"];
  for (const i of [0, 1, 2]) {
    const text = `${align("z &= 0")}\n\n${align(...lines.map((line, k) => (k === i ? `${line} ${tag(1, "a")}\n ` : line)))}`;
    assert.deepStrictEqual(scan(text), { count: 4, labels: [{ label: "eq:a", index: 1 + i }] });
  }
  const starred = align(`e &= 1 ${tag(7, "e")}`).replaceAll("{align}", "{align*}");
  assert.deepStrictEqual(labeled(starred), []); // no count to join: it keeps kiloJoule's number

  // what the Markdown renderer is given, and gives back
  const drawn = [];
  const md = { inline: { ruler: { before: () => {} } }, utils: { escapeHtml: (/** @type {string} */ t) => t },
    render: (/** @type {string} */ text) => (drawn.push(text), `${text}<annotation>${text}</annotation>`) };
  extend(md);
  assert.ok(!md.render(cell).includes("\\tag") && drawn[0].includes("&= 2  %kilojoule-note{1}"));
  assert.ok(md.render(starred).includes("\\tag{7}") && md.render("\\tag{3}").includes("\\tag{3}"));
  const span = '<span data-kilojoule-eqref="eq:b" data-written="(2)">(2)</span>';
  assert.ok(md.render("From <!--kilojoule-eqref{eq:b}-->(2)<!--/kilojoule-eqref-->.").startsWith(`From ${span}.`));
  assert.strictEqual(md.render("c &= 4 \\qquad %kilojoule-eqref{eq:b}\n    \\text{(2)}"),
    `c &= 4 \\qquad \\text{${span}}<annotation>c &= 4 \\qquad \\text{(2)}</annotation>`);
});

/** A file of media/, or of VS Code's own, that a notebook's page loads @param {string} file */
const pages = async (file) => import(`data:text/javascript;base64,${fs.readFileSync(file).toString("base64")}`);
const FOOTNOTES = path.join(__dirname, "..", "media", "footnotes.js");

/** What `raise` asks of a page's elements, for those KaTeX writes */
class Drawn {
  constructor(classes = "", style = "", /** @type {Drawn | null} */ parent = null) {
    this.classes = classes.split(" ");
    this.style = /** @type {Record<string, string>} */ (Object.fromEntries([...style.matchAll(/([\w-]+):([^;]*)/g)].map((m) => [m[1], m[2]])));
    this.parent = parent;
    this.children = /** @type {Drawn[]} */ ([]);
    parent?.children.push(this);
  }
  get childElementCount() { return this.children.length; }
  get firstElementChild() { return this.children[0] ?? null; }
  get lastElementChild() { return this.children.at(-1) ?? null; }
  get previousElementSibling() { return this.parent?.children[this.parent.children.indexOf(this) - 1] ?? null; }
  matches(/** @type {string} */ selector) { return this.classes.includes(selector.slice(1)); }
  /** @returns {Drawn[]} */
  querySelectorAll(/** @type {string} */ selector) {
    const [own, above] = selector.split(" > ").reverse();
    return this.children.flatMap((e) => [...(e.matches(own) && (!above || this.matches(above)) ? [e] : []), ...e.querySelectorAll(selector)]);
  }
  querySelector(/** @type {string} */ selector) { return this.querySelectorAll(selector)[0] ?? null; }
  static read(/** @type {string} */ html) {
    const page = new Drawn();
    let at = page;
    for (const [, end, attributes, empty] of html.matchAll(/<(\/?)[a-z][\w-]*([^>]*?)(\/?)>/g)) {
      if (end) at = at.parent ?? page;
      else {
        const its = (/** @type {string} */ name) => new RegExp(`\\b${name}="([^"]*)"`).exec(attributes)?.[1];
        const made = new Drawn(its("class"), its("style"), at);
        if (!empty) at = made;
      }
    }
    return page;
  }
}

test("a step's number is beside the first of its rows, as VS Code draws them", async () => {
  const own = (/** @type {string} */ name, /** @type {string} */ file) =>
    pages(path.join(vscode.extensions.getExtension(`vscode.${name}`).extensionPath, "notebook-out", file));
  const node = () => ({ classList: { add: () => {} }, append: () => {}, appendChild: () => {}, content: { append: () => {}, appendChild: () => {} } });
  const page = /** @type {any} */ (globalThis);
  const had = page.document;
  // they only add their styles to the page
  page.document = { createElement: node, head: node(), documentElement: { style: { getPropertyValue: () => "" } } };
  /** @type {any} */
  let md;
  try {
    const renderer = await (await own("markdown-language-features", "index.js")).activate({ workspace: { isTrusted: true }, settings: {} });
    await (await own("markdown-math", "katex.js")).activate({ getRenderer: async () => renderer });
    renderer.extendMarkdownIt((/** @type {any} */ it) => (md = it));
  } finally {
    page.document = had;
  }
  const { raise } = await pages(path.join(__dirname, "..", "media", "equations.js"));
  const tops = (/** @type {string} */ environment, /** @type {string[]} */ ...lines) => {
    const text = `\\begin{${environment}}\n${lines.join(" \\\\\n")}\n\\end{${environment}}`;
    const drawn = Drawn.read(md.render(text, { outputItem: { id: "x", mime: "text/markdown", metadata: {}, text: () => text } }));
    raise(drawn);
    return drawn.querySelectorAll(".eqn-num").map((number) => number.style.top);
  };
  const step = "\\begin{aligned} a &= b \\\\ &= c \\\\ &= d \\end{aligned}";
  const [first, line, last] = tops("gather", step, "e = f", `${step} \\notag`, step);
  assert.ok(parseFloat(first) < -1 && parseFloat(first) > -2 && last === first, `${first}, ${last}`); // a row above the middle of three
  assert.strictEqual(line, undefined);
  // what has its number on its own line stays: a matrix in a step, and a calculation's lines
  assert.deepStrictEqual(tops("gather", "x = \\begin{bmatrix} 1 \\\\ 2 \\end{bmatrix}"), [undefined]);
  assert.deepStrictEqual(tops("align", "a &= b", `&= ${step} \\notag`), [undefined]);
});

test("a cell's footnotes are marked, and listed at its end", async () => {
  const { draw, mark, nearest, written } = await pages(FOOTNOTES);
  // the exports have the same cases (tests/test_notes.py)
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "..", "tests", "footnotes.json"), "utf8"));
  for (const { what, cells, shown } of cases) {
    const places = cells.map((/** @type {string} */ text) => ({ text, notes: written(text) }));
    const drawn = cells.map((/** @type {string} */ text, /** @type {number} */ i) => draw(text, "symbols", (name) => nearest(places, i, name)));
    assert.deepStrictEqual(drawn, shown, what);
  }
  // the marks are kiloJoule's (kilojoule/_showcalc/notes.py)
  const some = (/** @type {any} */ kind) => [1, 5, 6, 9, 10, 35, 36].map((n) => mark(n, kind)).join(" ");
  assert.deepStrictEqual(["symbols", "letters", "numbers"].map(some),
    ["† ‖ †† ¶¶ a z aa", "a e f i j ai aj", "1 5 6 9 10 35 36"]);
});

test("VS Code's Markdown renderer draws footnotes, with notes from other cells", async () => {
  const languages = vscode.extensions.getExtension("vscode.markdown-language-features").extensionPath;
  const { activate } = await pages(path.join(languages, "notebook-out", "index.js"));
  const node = () => ({ classList: { add: () => {} }, append: () => {}, appendChild: () => {}, content: { append: () => {}, appendChild: () => {} } });
  const page = /** @type {any} */ (globalThis);
  const had = page.document;
  // it only adds its styles to the page
  page.document = { createElement: node, head: node(), documentElement: { style: { getPropertyValue: () => "" } } };
  let renderer, md, tell;
  try {
    renderer = await activate({ workspace: { isTrusted: true }, settings: {} });
  } finally {
    page.document = had;
  }
  /** @type {any[]} */
  const again = []; // what's drawn a second time
  renderer.renderOutputItem = (/** @type {any} */ item) => void again.push(item.id);
  const sent = [];
  await (await pages(FOOTNOTES)).activate({ getRenderer: async () => renderer, onDidReceiveMessage: (/** @type {any} */ f) => (tell = f),
    postMessage: (/** @type {any} */ m) => sent.push(m) });
  assert.deepStrictEqual(sent, [{ type: "ready" }]);
  renderer.extendMarkdownIt((/** @type {any} */ it) => (md = it));
  const item = (/** @type {string} */ id, /** @type {string} */ text) => ({ id, mime: "text/markdown", metadata: {}, text: () => text });
  const draw = (/** @type {string} */ text, id = "x") => md.render(text, { outputItem: item(id, text) }).replace(/ (data-line|dir|class)="[^"]*"/g, "");

  const listed = (/** @type {string} */ m, /** @type {string} */ note) => `<hr width="25%" align="left">\n<p><small><sup>${m}</sup> ${note}</small></p>\n`;
  assert.strictEqual(draw("T[^a]\n\n[^a]: *Given*"), `<p>T<sup>†</sup></p>\n${listed("†", "<em>Given</em>")}`);
  assert.match(draw("| T |\n|---|\n| 300[^a] |\n\n[^a]: note"), /<td>300<sup>†<\/sup><\/td>/);
  assert.match(draw("[^c]\n\n[^c]: - x\n    - y"), /<ul>\n<li>x<\/li>\n<li>y<\/li>\n<\/ul>\s*<\/small>/);
  assert.match(draw("# Given[^a]\n\n[^a]: note"), /<h1 id="given">Given<sup>†<\/sup><\/h1>/); // a link to it has no mark in its address
  assert.strictEqual(draw("T\n\n[^a]: Given & *so*"), "<p>T</p>\n<p><small>[^a]: Given &amp; <em>so</em></small></p>\n");

  // told of the other cells, what has a mark is drawn again, and nothing else is
  const shown = [item("m1", "M[^n]"), item("o1", "O[^n]"), item("m2", "[^n]: note"), item("m3", "none")];
  for (const one of shown) renderer.renderOutputItem(one, { isConnected: true });
  assert.strictEqual(draw("M[^n]", "m1"), "<p>M[^n]</p>\n");
  again.length = 0;
  const places = [{ text: "[^n]: above" }, { text: "M[^n]" }, { text: "[^n]: note" }, { id: "o1" }];
  tell({ marks: "symbols", places });
  assert.deepStrictEqual(again, ["m1", "o1"]);
  assert.strictEqual(draw("M[^n]", "m1"), `<p>M<sup>†</sup></p>\n${listed("†", "note")}`);
  tell({ marks: "symbols", places });
  assert.strictEqual(again.length, 2);
  tell({ marks: "letters", places });
  assert.strictEqual(draw("O[^n]", "o1"), `<p>O<sup>a</sup></p>\n${listed("a", "note")}`);
});

test("a notebook's page is told of its notes, and of the marks its setup() asks for", async () => {
  const { footnotes, kilojoule } = api;
  /** @type {{ marks: string, places: any[] }[]} */
  const told = [];
  const { messaging } = footnotes;
  footnotes.messaging = { postMessage: (/** @type {any} */ message) => (told.push(message), Promise.resolve(true)) };
  const use = kilojoule.use;
  let asked = 0;
  kilojoule.use = (/** @type {any[]} */ ...of) => (asked++, use.apply(kilojoule, of));
  const kinds = () => told.map(({ marks }) => marks);
  const markup = (/** @type {string} */ text) => new vscode.NotebookCellData(vscode.NotebookCellKind.Markup, text, "markdown");
  try {
    const editor = await open("notes.ipynb", [`${SETUP.slice(0, -1)}, display={"note_marks": "letters"})`, "%%kilojoule\n'T[^a]'\n'[^a]: note'"]);
    await sleep(500);
    asked = 0;
    await footnotes.refresh();
    assert.strictEqual(asked, 0); // a %%kilojoule cell lists its own
    const change = async (/** @type {vscode.NotebookEdit} */ made) => {
      const edit = new vscode.WorkspaceEdit();
      edit.set(editor.notebook.uri, [made]);
      await vscode.workspace.applyEdit(edit);
    };
    await change(vscode.NotebookEdit.insertCells(0, [markup("T[^a]"), markup("none"), markup("[^a]: note")]));
    const texts = () => told.at(-1)?.places.map(({ text }) => text);
    await until(() => JSON.stringify(texts()) === '["T[^a]","[^a]: note"]', "the page to be told of the notes", 10);
    // a note rewritten, and an output with a mark
    const output = new vscode.NotebookCellOutput([vscode.NotebookCellOutputItem.text("U[^a]", "text/markdown")]);
    const [setup, last] = [3, 2].map((i) => editor.notebook.cellAt(i));
    await change(vscode.NotebookEdit.replaceCells(new vscode.NotebookRange(3, 4), [Object.assign(
      new vscode.NotebookCellData(setup.kind, setup.document.getText(), "python"), { outputs: [output] })]));
    await until(() => typeof told.at(-1)?.places[2]?.id === "string", "the page to be told of an output", 10);
    const words = new vscode.WorkspaceEdit();
    words.insert(last.document.uri, new vscode.Position(0, 6), "new ");
    await vscode.workspace.applyEdit(words);
    await until(() => texts()?.[1] === "[^a]: new note", "the page to be told of the change", 10);

    await footnotes.refresh();
    assert.strictEqual(kinds().at(-1), "letters");
    // the page opens: with what's known, and then with what kiloJoule says
    footnotes.marks.delete(editor.notebook);
    told.length = 0;
    await footnotes.opened(editor);
    await footnotes.opened(editor);
    assert.deepStrictEqual(kinds(), ["symbols", "letters", "letters"]);
  } finally {
    footnotes.messaging = messaging;
    kilojoule.use = use;
  }
});

test("the math in a table is found, and a price isn't", async () => {
  const uri = (/** @type {string} */ name) => vscode.Uri.file(path.join(__dirname, "..", "media", name));
  const source = fs.readFileSync(uri("tables.js").fsPath);
  const { parts } = await import(`data:text/javascript;base64,${source.toString("base64")}`);
  assert.deepStrictEqual(parts("$c_{v}$ [kJ/kg/K]"), ["", "c_{v}", " [kJ/kg/K]"]);
  assert.deepStrictEqual(parts("$T$ and $\\dot{Q}$"), ["", "T", " and ", "\\dot{Q}", ""]);
  for (const text of ["from $5 to $6", "$5", "$5-$6", "a \\$5 and \\$6$", "$$", "$ T $"]) assert.deepStrictEqual(parts(text), [text]);
  // both of VS Code's own renderers are added to: a table comes as Markdown or as HTML
  const { notebookRenderer } = vscode.extensions.getExtension("johnfmaddox.kilojoule").packageJSON.contributes;
  const added = Object.fromEntries(notebookRenderer.map((r) => [r.entrypoint.path, r.entrypoint.extends]));
  assert.strictEqual(added["./media/tables.js"], "vscode.markdown-it-renderer");
  assert.strictEqual(added["./media/tables-html.js"], "vscode.builtin-renderer");
});

test("kiloJoule stops while the software is replaced, and what's asked waits", async () => {
  const { kilojoule } = api;
  const { backend } = kilojoule;
  await kilojoule.pause();
  assert.ok(backend.process.exitCode !== null || backend.process.signalCode !== null);
  const asked = kilojoule.use(api.target.uri, []).then(() => "answered");
  assert.strictEqual(await Promise.race([asked, sleep(1000)]), undefined);
  kilojoule.resume();
  assert.strictEqual(await asked, "answered");
});

test("a Python without kiloJoule says so, and offers to choose another", async () => {
  await open("h.ipynb", [SETUP]);
  const told = [];
  const tell = api.session.tell;
  api.session.tell = (m) => void told.push(m);
  const config = vscode.workspace.getConfiguration("kilojoule");
  const python = config.get("pythonPath");
  try {
    await config.update("pythonPath", path.join(folder, "nowhere", "python"), vscode.ConfigurationTarget.Global);
    const problem = await until(() => told.find((m) => m.type === "problem"), "the problem");
    assert.match(problem.message, /Python didn't start/);
    assert.strictEqual(problem.action, "python");
  } finally {
    api.session.tell = tell;
    await config.update("pythonPath", python, vscode.ConfigurationTarget.Global);
  }
  await until(() => api.session.now, "kiloJoule again", 60);
});

exports.run = async () => {
  api = await vscode.extensions.getExtension("johnfmaddox.kilojoule")?.activate();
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
