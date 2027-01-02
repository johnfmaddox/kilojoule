"""Run the notebooks of the site tools/build_lite.py made, in a browser, and say how each cell went

    python tools/test_lite.py [--site FOLDER] [--only TEXT] [--browser chromium|firefox|webkit]

Then it tries the Formulas, Snippets and Figures views of kiloJoule's JupyterLab
extension (jupyterlab/), in JupyterLab's interface and in Jupyter Notebook's
(``--only views`` for these alone): a search, the formula picked with its
math drawn, a cell inserted from each view, a solid's properties looked up
in the Properties view, the Tab stops of what's
inserted, with the keys pressed as a person would, and what the Settings and
Homework views show where there's no Python but the browser's.
tools/test_lab.py tries those two in a JupyterLab server.

Needs Playwright with a browser (``pip install playwright``, ``playwright
install chromium``) and the network, since the site takes Pyodide from its
CDN. The notebook with real fluids takes a few minutes.
"""

import argparse
import functools
import http.server
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent

#: opens nothing itself: waits for the notebook the address names, runs it, gives its cells
RUN = """async () => {
  const app = window.jupyterapp;
  let panel;
  for (let i = 0; i < 600 && !(panel && panel.content && panel.sessionContext); i++) {
    await new Promise(r => setTimeout(r, 200));
    panel = app.shell.currentWidget;
  }
  await panel.context.ready;
  await panel.sessionContext.ready;
  await app.commands.execute('notebook:run-all-cells');
  return panel.content.model.toJSON().cells;
}"""


#: tries the views beside the notebook the address names; gives what it saw
VIEWS = """async () => {
  const wait = async (what, test, seconds = 240) => {
    for (let i = 0; i < seconds * 5; i++) {
      if (await test()) return;
      await new Promise(r => setTimeout(r, 200));
    }
    throw new Error(`waited ${seconds} s for ${what}`);
  };
  await wait("the extension", () => window.kjLab, 120);
  const session = window.kjLab.session;
  const app = session.app;
  const [formulas, snippets, figures] = session.pages;
  const $ = (page, id) => page.node.querySelector("#" + id);
  await wait("a notebook", () => app.shell.currentWidget?.content?.widgets?.length);
  const notebook = app.shell.currentWidget.content;
  const cells = () => notebook.widgets.map(c => c.model.sharedModel.getSource());
  const seen = {};

  await app.commands.execute("kilojoule:formulas");
  await wait("the formulas", () => $(formulas, "results").children.length > 100);
  seen.formulas = $(formulas, "count").textContent;
  $(formulas, "words").value = "churchill bernstein";
  $(formulas, "words").dispatchEvent(new Event("input"));
  await wait("the search", () => $(formulas, "results").children.length === 1, 30);
  await wait("the formula found", () => $(formulas, "about").textContent.includes("Churchill"), 30);
  await wait("its math", () => $(formulas, "about").querySelector("mjx-container"), 30);
  seen.shown = $(formulas, "about").textContent.trim().slice(0, 40);
  const before = cells().length;
  $(formulas, "insert").click();
  await wait("the formula's cell", () => cells().length === before + 1, 30);
  seen.formulaCell = cells()[notebook.activeCellIndex];

  await app.commands.execute("kilojoule:snippets");
  await wait("the snippets", () => $(snippets, "results").children.length > 10, 30);
  seen.snippets = $(snippets, "count").textContent;
  await wait("a snippet's code", () => $(snippets, "about").querySelector("pre"), 30);
  $(snippets, "insert").click();
  await wait("the snippet's cell", () => cells().length === before + 2, 30);
  seen.snippetCell = cells()[notebook.activeCellIndex];

  await app.commands.execute("kilojoule:figures");
  await wait("the figures", () => $(figures, "results").querySelectorAll("img").length > 30, 30);
  seen.figures = $(figures, "count").textContent;
  seen.room = figures.node.clientHeight; // with the views before it open until now
  await wait("their pictures", () => [...$(figures, "results").querySelectorAll("img")].every(img => img.naturalWidth), 30);
  $(figures, "words").value = "tube cut across";
  $(figures, "words").dispatchEvent(new Event("input"));
  await wait("the tube", () => $(figures, "about").textContent.includes("fs.tube("), 30);
  $(figures, "insert").click();
  await wait("the figure's cell", () => cells().length === before + 3, 30);
  seen.figureCell = cells()[notebook.activeCellIndex];
  // the notebook's own first cell hasn't run
  await app.shell.currentWidget.sessionContext.session.kernel.requestExecute({ code: "import kilojoule as kj" }).done;
  await app.commands.execute("notebook:run-cell");
  const outputs = notebook.widgets.find(c => c.model.sharedModel.getSource() === seen.figureCell).model.outputs;
  await wait("the figure drawn", () => outputs.length > 0, 240);
  seen.figureOutputs = outputs.toJSON().map(o => o.output_type + " " + Object.keys(o.data ?? {}).join(" ") + (o.evalue ?? "") + (o.text ?? ""));
  seen.notices = session.pages.map(page => $(page, "notice").hidden ? "" : $(page, "notice").textContent);
  return seen;
}"""


#: for the Tab stops: window.kjTry, to ask about the cell in use and to insert in it
TRY = """() => {
  const session = window.kjLab.session;
  const notebook = () => session.app.shell.currentWidget.content;
  const view = () => notebook().activeCell.editor.editor;
  window.kjTry = {
    // the cell in use: its text, what's selected, the stop the cursor is at and its list
    cell() {
      const state = view().state, stops = session.stops?.stopsOf(view());
      const shown = document.querySelector("ul.kj-choices");
      return {
        text: state.doc.toString(),
        selected: state.selection.ranges.map(r => state.sliceDoc(r.from, r.to)),
        cursor: state.selection.main.head,
        stop: stops ? stops.number : null,
        list: stops?.list ?? null,
        shown: shown ? [...shown.children].map(li => (li.getAttribute("aria-selected") === "true" ? "*" : "") + li.textContent) : null,
        index: notebook().activeCellIndex,
        mode: notebook().mode,
        focused: view().hasFocus,
      };
    },
    cells: (snippets) => session.insertCells(notebook(), snippets.map(snippet => ({ snippet, text: "(no stops)" }))),
    // at the end of a cell with this text
    cursor: async (before, snippet) => {
      await session.insertCells(notebook(), [{ snippet: "$0", text: "" }]);
      view().dispatch({ changes: { from: 0, insert: before }, selection: { anchor: before.length } });
      await session.insertAtCursor(notebook(), { snippet, text: "(no stops)" });
    },
    // each snippet and formula's code as the kernel reads its stops and as stops.js does: the ones that differ
    async differ() {
      const kernel = session.kilojoule, found = [];
      const same = (id, code) => window.kjStops.parse(code.snippet).text === code.text || found.push(id);
      const { snippets } = await kernel.ask("snippets.find", { text: "" });
      for (const { id } of snippets)
        for (const example of [false, true])
          for (const code of (await kernel.ask("snippets.insert", { id, example, cells: [] })).cells) same(id, code);
      const { figures } = await kernel.ask("figures.find", { text: "" });
      for (const { id } of figures)
        for (const whole of [false, true]) same(id, (await kernel.ask("figures.insert", { id, whole, cells: [] })).cells[0]);
      const { formulas } = await kernel.ask("formulas.find", { text: "" });
      for (const { id } of formulas)
        for (const comments of [true, false]) same(id, await kernel.ask("formulas.call", { id, comments }));
      return { read: snippets.length + figures.length + formulas.length, differ: [...new Set(found)] };
    },
  };
}"""


#: window.kjSee(id): a view's groups as the page shows them: [label, note, [[step id, state, label, note], ...]]
SEE = """() => {
  window.kjSee = (id) => {
    const view = document.getElementById(`kilojoule-${id}`);
    const text = (node, name) => node.querySelector(`:scope > .kj-${name}, :scope > button > .kj-${name}`)?.textContent ?? "";
    return {
      said: view.querySelector(".kj-said").hidden ? "" : view.querySelector(".kj-said").textContent,
      log: view.querySelector(".kj-log pre")?.textContent ?? "",
      heading: view.querySelector(".kj-log header .kj-label")?.textContent ?? "",
      groups: [...view.querySelectorAll(".kj-group")].map(group => [
        text(group.querySelector("header"), "label"), text(group.querySelector("header"), "note"),
        [...group.querySelectorAll("li")].map(row => [row.dataset.step, row.dataset.state, text(row, "label"), text(row, "note")]),
      ]),
    };
  };
}"""


#: tries the Properties view beside the notebook; gives what it saw. `fluid`: a fluid's state too
#: (CoolProp, which a browser's Python takes a minute to load)
PROPERTIES = """async (fluid) => {
  const wait = async (what, test, seconds = 60) => {
    for (let i = 0; i < seconds * 5; i++) {
      if (await test()) return;
      await new Promise(r => setTimeout(r, 200));
    }
    throw new Error(`waited ${seconds} s for ${what}`);
  };
  const session = window.kjLab.session, app = session.app;
  const view = session.pages.find(p => p.page.id === "properties");
  const $ = id => view.node.querySelector("#" + id);
  const notebook = app.shell.currentWidget.content;
  const cells = () => notebook.widgets.map(c => c.model.sharedModel.getSource());
  const type = (input, text) => { input.value = text; input.dispatchEvent(new Event("input")); };
  const choose = (select, value) => { select.value = value; select.dispatchEvent(new Event("change")); };
  const values = () => Object.fromEntries([...$("values").querySelectorAll("tr")].map(r => [r.cells[0].textContent, r.querySelector(".value").textContent]));
  const seen = {};

  await app.commands.execute("kilojoule:properties");
  await wait("the list", () => $("results").querySelectorAll("li:not(.group)").length > 100);
  seen.count = $("count").textContent;
  seen.kinds = [...$("kind").options].map(o => o.textContent.replace(/ \\(.*/, ""));
  type($("words"), "copper");
  await wait("copper", () => $("about").textContent.includes("pure copper") && $("rows").querySelector("input"), 30);
  seen.found = [...$("results").querySelectorAll("li")].map(li => li.textContent);
  seen.example = $("about").textContent.includes('copper = kj.solid.Properties("copper")');
  type($("rows").querySelector("input"), "300");
  type($("rows").querySelectorAll("input")[1], "K");
  $("state").requestSubmit();
  await wait("copper's properties", () => $("values").querySelector("table"), 60);
  seen.copper = values();
  seen.symbols = [...$("values").querySelectorAll(".symbol")].map(c => c.textContent);
  seen.sources = $("values").querySelector(".sources")?.textContent.includes("NSRDS") ?? false;
  const before = cells().length;
  choose($("what"), "load");
  $("insert").click();
  await wait("the cell that loads it", () => cells().length === before + 1, 30);
  seen.load = cells()[notebook.activeCellIndex];
  choose($("what"), "lookup");
  choose($("find"), "thermal_conductivity");
  $("magic").checked || $("magic").click();
  $("insert").click();
  await wait("the cell that looks it up", () => cells().length === before + 2, 30);
  seen.lookup = cells()[notebook.activeCellIndex];
  seen.stops = !!session.stops?.stopsOf(notebook.activeCell.editor.editor);
  // a state that can't be says why, where it was asked
  type($("rows").querySelectorAll("input")[1], "kPa");
  $("state").requestSubmit();
  await wait("what's wrong with it", () => $("values").querySelector(".error"), 30);
  seen.wrong = $("values").querySelector(".error").textContent;
  // a compressible flow calculator: the same form, with its own words and a value to start from
  type($("words"), "normal shock");
  await wait("the normal shock", () => $("about").textContent.includes("NormalShock") && $("rows").querySelectorAll("input")[2]?.value === "2", 30);
  seen.shockWords = [...$("what").options].map(o => o.textContent).concat($("state").querySelector("button").textContent);
  seen.shockForm = [...$("rows").querySelectorAll("select, input")].map(f => (f.disabled ? "fixed " : "") + f.value);
  $("state").requestSubmit();
  await wait("the shock's row", () => values().pressure_ratio, 60);
  seen.shock = values();
  choose($("what"), "lookup");
  choose($("find"), "pressure_ratio");
  $("insert").click();
  await wait("the shock's cell", () => cells().length === before + 3, 30);
  seen.shockCell = cells()[notebook.activeCellIndex];
  if (fluid) {
    type($("words"), "water");
    await wait("water", () => $("about").textContent.includes("7732-18-5") && view.node.querySelector("#model"), 30);
    seen.models = [...view.node.querySelector("#model").options].map(o => o.textContent);
    type($("rows").querySelectorAll("input")[0], "100");
    choose($("rows").querySelectorAll("select")[1], "quality");
    type($("rows").querySelectorAll("input")[2], "1");
    $("state").requestSubmit();
    await wait("the steam's properties", () => $("values").querySelector("table"), 120);
    seen.steam = values();
    choose(view.node.querySelector("#model"), "idealgas");
    seen.gasForm = [...$("rows").querySelectorAll("select")].map(sel => sel.value);
    // humid air: two of its properties, at a pressure that starts at 1 atm
    type($("words"), "humid air");
    await wait("humid air", () => $("about").textContent.includes("humidair.Properties") && $("rows").querySelectorAll("select").length === 3, 30);
    const fields = () => [...$("rows").querySelectorAll("select, input")];
    seen.humidForm = fields().map(f => (f.disabled ? "fixed " : "") + f.value);
    type(fields()[4], "25");
    type(fields()[7], "0.5");
    $("state").requestSubmit();
    await wait("humid air's properties", () => values().humidity_ratio, 120);
    seen.atOneAtm = values();
    type(fields()[1], "80");
    type(fields()[2], "kPa");
    $("state").requestSubmit();
    await wait("humid air at another pressure", () => values().pressure === "80 kPa", 60);
    seen.at80kPa = values();
    choose($("what"), "lookup");
    choose($("find"), "humidity_ratio");
    $("insert").click();
    await wait("humid air's lookup", () => cells().length === before + 4, 30);
    seen.humidLookup = cells()[notebook.activeCellIndex];
  }
  choose($("what"), "load");
  return seen;
}"""


def property_problems(page, fluid=False):
    """Try the Properties view in the notebook `VIEWS` left open; what's wrong, as lines of text"""
    try:
        seen = page.evaluate(PROPERTIES, fluid)
    except Exception as error:
        return [str(error).splitlines()[0]]
    found = []

    def check(what, test, shown):
        if not test:
            found.append(f"{what}: {json.dumps(shown)[:400]}")

    check("the count of substances", seen["count"].startswith("300 of ") and seen["count"].endswith(" substances and materials"), seen["count"])
    check("the kinds to keep the list to", seen["kinds"] == ["any", "Fluids", "Humid air", "Compressible flow", "Liquids", "Solids", "Surfaces",
                                                             "Ideal gases"], seen["kinds"])
    check("what a search for copper lists", seen["found"][:2] == ["Solids", "coppermetal"] and "Surfaces" in seen["found"], seen["found"])
    check("copper's example code", seen["example"], seen["example"])
    check("copper's properties at 300 K", seen["copper"].get("temperature") == "300 K" and seen["copper"].get("thermal_conductivity", "").startswith("398 W")
          and "density" in seen["copper"] and seen["symbols"][:2] == ["T", "k"] and seen["sources"], [seen["copper"], seen["symbols"], seen["sources"]])
    check("the cell that loads it", seen["load"] == 'copper = kj.solid.Properties("copper")', seen["load"])
    check("the cell that looks a property up", seen["lookup"] == '%%kilojoule\nT_1 = Quantity(300, "K")\nk_1 = copper.thermal_conductivity(temperature=T_1)' and seen["stops"],
          [seen["lookup"], seen["stops"]])
    check("what's said of a state that can't be", "aren't units of temperature" in seen["wrong"], seen["wrong"])
    check("a calculator's own words", seen["shockWords"] == ["the lines that find its values", "one value, from those below", "Calculate"],
          seen["shockWords"])
    check("a calculator's form: the ratio of specific heats, then a value to start from",
          seen["shockForm"][:5] == ["fixed heat_capacity_ratio", "1.4", "", "Mach_number_ahead", "2"], seen["shockForm"])
    check("a normal shock's row", seen["shock"].get("pressure_ratio") == "4.5" and seen["shock"].get("Mach_number_behind") == "0.57735", seen["shock"])
    check("the cell that finds one of its values", seen["shockCell"] == (
        "%%kilojoule\ngamma = 1.4\nMa_1 = 2\nshock = kj.compressible.NormalShock(gamma, Ma=Ma_1)\np_ratio = shock.p_ratio"), seen["shockCell"])
    if fluid:
        check("water's two models", seen["models"] == ["real fluid", "ideal gas"], seen["models"])
        check("steam's properties", seen["steam"].get("pressure", "").startswith("101.42") and seen["steam"].get("phase") == "two-phase", seen["steam"])
        check("the ideal gas's form", seen["gasForm"] == ["temperature", "pressure"], seen["gasForm"])
        check("humid air's form: a pressure, then two of its own", seen["humidForm"][:4] == ["fixed pressure", "1", "atm", "temperature"]
              and seen["humidForm"][6] == "relative_humidity", seen["humidForm"])
        check("humid air at 1 atm", seen["atOneAtm"].get("humidity_ratio") == "0.0099257 kg/kg" and seen["atOneAtm"].get("pressure") == "1 atm", seen["atOneAtm"])
        check("humid air at 80 kPa", seen["at80kPa"].get("humidity_ratio") == "0.012617 kg/kg", seen["at80kPa"])
        check("humid air's lookup, with its pressure", seen["humidLookup"] == (
            '%%kilojoule\np_1 = Quantity(80, "kPa")\nT_1 = Quantity(25, "degC")\nphi_1 = 0.5\n'
            "omega_1 = humid_air.humidity_ratio(temperature=T_1, relative_humidity=phi_1, pressure=p_1)"),
            seen["humidLookup"])
    return found


#: tries the Plots view beside the notebook; gives what it saw. `fluid`: a fluid's diagram too
#: (CoolProp, which a browser's Python takes a minute to load)
PLOTS = """async (fluid) => {
  const wait = async (what, test, seconds = 60) => {
    for (let i = 0; i < seconds * 5; i++) {
      if (await test()) return;
      await new Promise(r => setTimeout(r, 200));
    }
    throw new Error(`waited ${seconds} s for ${what}`);
  };
  const session = window.kjLab.session, app = session.app;
  const view = session.pages.find(p => p.page.id === "plots");
  const $ = id => view.node.querySelector("#" + id);
  const notebook = app.shell.currentWidget.content;
  const cells = () => notebook.widgets.map(c => c.model.sharedModel.getSource());
  const type = (input, text) => { input.value = text; input.dispatchEvent(new Event("input")); };
  const field = name => $("options").querySelector(`[data-field="${name}"]`);
  const drawn = () => $("picture").querySelector("img, .error");
  const seen = {};

  await app.commands.execute("kilojoule:plots");
  await wait("the list", () => $("results").querySelectorAll("li:not(.group)").length > 10);
  seen.count = $("count").textContent;
  seen.groups = [...$("results").querySelectorAll("li.group")].map(li => li.textContent);
  type($("words"), "conductivity");
  await wait("the property's plot", () => field("substance") && field("property"), 30);
  seen.fields = [...$("options").querySelectorAll("[data-field]")].map(f => f.dataset.field + "=" + f.value);
  $("draw").click();
  await wait("copper's conductivity", drawn, 120);
  await wait("its picture", () => $("picture").querySelector("img")?.naturalWidth, 30).catch(() => {});
  seen.curve = [$("picture").querySelector("img")?.naturalWidth ?? 0, $("picture").textContent];
  type(field("property"), "quality");
  $("draw").click();
  await wait("what's wrong with it", () => $("picture").querySelector(".error"), 60);
  seen.wrong = $("picture").textContent;
  type(field("property"), "k"); // its symbol does too
  const before = cells().length;
  $("insert").click();
  await wait("the plot's cell", () => cells().length === before + 1, 30);
  seen.cell = cells()[notebook.activeCellIndex];
  seen.stops = !!session.stops?.stopsOf(notebook.activeCell.editor.editor);
  // a fluid flow plot: a nozzle, drawn by its tool, with a line on what it shows
  type($("words"), "nozzle");
  await wait("the nozzle", () => field("p_back") && field("A_exit"), 30);
  $("draw").click();
  await wait("the nozzle's picture", () => $("picture").querySelector("img")?.naturalWidth || $("picture").querySelector(".error"), 180);
  seen.nozzle = [$("picture").querySelector("img")?.naturalWidth ?? 0, $("picture").textContent];
  $("insert").click();
  await wait("the nozzle's cell", () => cells().length === before + 2, 30);
  seen.nozzleCell = cells()[notebook.activeCellIndex];
  if (fluid) {
    type($("words"), "T-s diagram");
    await wait("the T-s diagram", () => field("fluid") && field("states"), 30);
    type(field("fluid"), "R134a");
    type(field("states"), "1");
    $("draw").click();
    await wait("the diagram", () => $("picture").querySelector("img")?.naturalWidth, 180);
    // this notebook has no states yet: the view reads its table, and says so
    seen.diagram = [$("picture").querySelector("img").naturalWidth, $("picture").textContent];
    $("insert").click();
    await wait("the diagram's cell", () => cells().length === before + 3, 30);
    seen.diagramCell = cells()[notebook.activeCellIndex];
  }
  type($("words"), "line plot");
  await wait("the line plot", () => $("about").textContent.includes("One quantity against another") && $("about").querySelector("img"), 30);
  seen.snippet = [$("drawing").hidden, $("withExample").hidden, $("options").children.length];
  return seen;
}"""


def plot_problems(page, fluid=False):
    """Try the Plots view in the notebook `VIEWS` left open; what's wrong, as lines of text"""
    try:
        seen = page.evaluate(PLOTS, fluid)
    except Exception as error:
        return [str(error).splitlines()[0]]
    found = []

    def check(what, test, shown):
        if not test:
            found.append(f"{what}: {json.dumps(shown)[:400]}")

    check("the count of plots", seen["count"].endswith(" plots") and " of " not in seen["count"], seen["count"])
    check("the kinds of plot", seen["groups"] == ["Property diagrams", "Properties", "Fluid flow", "Diagrams", "Plots"], seen["groups"])
    check("a nozzle, drawn, with what it does", seen["nozzle"][0] > 300 and seen["nozzle"][1].startswith("Shock in the nozzle: Mach 0.3803 at the exit"),
          seen["nozzle"])
    check("the nozzle's cell", seen["nozzleCell"].startswith('air = kj.idealgas.Properties("air")\nnozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, "K")')
          and seen["nozzleCell"].endswith("nozzle.plot()"), seen["nozzleCell"])
    check("what a property's plot asks for", seen["fields"][:3] == ["substance=copper", "property=thermal_conductivity", "from="], seen["fields"])
    check("copper's conductivity, drawn", seen["curve"][0] > 300 and seen["curve"][1] == "", seen["curve"])
    check("what's said of a property it doesn't have", "copper has no property 'quality'" in seen["wrong"], seen["wrong"])
    check("the cell that plots it", 'T_plot = Quantity(np.linspace(100, 1300, 101), "K")' in seen["cell"]
          and "copper.thermal_conductivity(temperature=T_plot))" in seen["cell"] and seen["stops"], [seen["cell"], seen["stops"]])
    if fluid:
        check("R134a's diagram, with the state the notebook doesn't have named", seen["diagram"][0] > 300
              and seen["diagram"][1] == "The states table has no specific entropy and temperature for 1 yet.", seen["diagram"])
        check("the diagram's cell", seen["diagramCell"] == ('r134a = kj.realfluid.Properties("R134a")\nTs = r134a.Ts_diagram()\n'
                                                           "for i in [1]:\n    Ts.plot_state(kj.states[i])"), seen["diagramCell"])
    check("a snippet's plot: its picture, nothing to type", seen["snippet"] == [True, False, 0], seen["snippet"])
    return found


def list_problems(page):
    """Try the Settings and Homework views where Python runs in the browser; what's wrong, as lines of text"""
    found = []
    page.evaluate(SEE)

    def shown(view, test, what):
        page.evaluate(f"window.kjLab.session.app.commands.execute('kilojoule:{view}')")
        try:
            page.wait_for_function(f"(() => {{ const seen = window.kjSee('{view}'); return {test}; }})()", timeout=60_000)
        except Exception:
            seen = page.evaluate(f"window.kjSee('{view}')")
            found.append(f"{what}: {json.dumps(seen)[:500]}")

    # the notebook's settings are read where it is; a step that starts another Python can't run here, and says so
    shown("settings", "seen.groups[0]?.[0] === 'This notebook' && seen.groups.at(-1)[0] === 'No file yet'", "the Settings view doesn't list the notebook")
    shown("homework", "seen.groups.length === 0 && seen.said.includes(\"a browser's Python can't\")", "the Homework view doesn't say why it can't check")
    return found


def stop_problems(page):
    """Try the Tab stops in the notebook `VIEWS` left open, pressing the keys; what's wrong, as lines of text"""
    found = []
    keys = page.keyboard

    def cell():
        page.wait_for_timeout(150)
        return page.evaluate("window.kjTry.cell()")

    def check(what, test, now):
        if not test:
            found.append(f"{what}: {json.dumps({k: v for k, v in now.items() if k != 'text'})} in {now['text'][-120:]!r}")

    page.evaluate(TRY)
    read = page.evaluate("window.kjTry.differ()")
    if read["differ"] or read["read"] < 300:
        found.append(f"stops.js and the kernel read {len(read['differ'])} of {read['read']} differently: {read['differ'][:5]}")

    # a formula, from its view: the name it assigns, then each argument
    page.evaluate("""async () => {
      const [formulas] = window.kjLab.session.pages;
      await window.kjLab.session.app.commands.execute("kilojoule:formulas");
      formulas.node.querySelector("#insert").click();
    }""")
    page.wait_for_function("window.kjTry.cell().stop === 1 && window.kjTry.cell().focused")
    now = cell()
    target = now["selected"][0]
    check("the formula's first stop isn't the name it assigns", f"\n{target} = kj.formulas.churchill_bernstein(" in now["text"], now)
    keys.type("Nu_typed")
    keys.press("Tab")
    now = cell()
    argument = now["selected"][0]
    check("Tab didn't go to the first argument",
          now["stop"] == 2 and "\nNu_typed = kj." in now["text"] and f"={argument}," in now["text"], now)
    keys.type("Re_typed")  # the cursor after a name: Tab is JupyterLab's key to complete it
    keys.press("Tab")
    now = cell()
    check("Tab after typing didn't go on", now["stop"] == 3 and "=Re_typed," in now["text"] and "\t" not in now["text"], now)
    keys.press("Shift+Tab")
    now = cell()
    check("Shift+Tab didn't go back", now["stop"] == 2 and now["selected"] == ["Re_typed"], now)
    keys.press("Escape")
    now = cell()
    check("Escape didn't leave the stops, in the cell still", now["stop"] is None and now["mode"] == "edit" and now["focused"], now)

    # a list to pick from, on the cell's first line, and a stop written twice
    page.evaluate(r"""window.kjTry.cells(['one = 1', 'pick(${1|"a","b\\,c","d"|}, ${2:x}, $2)$0'])""")
    now = cell()
    first = now["index"]
    check("the list isn't shown", now["stop"] == 1 and now["shown"] == ['*"a"', '"b,c"', '"d"'] and now["selected"] == ['"a"'], now)
    keys.press("ArrowDown")
    now = cell()
    check("the down arrow didn't pick the next", now["text"].startswith('pick("b,c", x') and now["shown"][1] == '*"b,c"', now)
    for _ in range(2):
        keys.press("ArrowUp")
    now = cell()
    check("the up arrow didn't go round, in the same cell", now["text"].startswith('pick("d", x') and now["index"] == first, now)
    keys.press("Enter")
    now = cell()
    check("Enter didn't go on to the stop written twice", now["stop"] == 2 and now["selected"] == ["x", "x"] and now["shown"] is None, now)
    keys.type("yy")
    keys.press("Tab")
    now = cell()
    check("the last Tab didn't leave it finished",
          now["text"] == 'pick("d", yy, yy)' and now["stop"] is None and now["cursor"] == len(now["text"]) and now["focused"], now)
    page.evaluate("""window.kjTry.cells(['pick(${1|"a","b"|})$0'])""")
    page.wait_for_timeout(150)
    page.click("ul.kj-choices li:nth-child(2)")
    now = cell()
    check("a click in the list didn't pick it", now["text"] == 'pick("b")' and now["stop"] is None and now["focused"], now)

    # JupyterLab's list of completions, open at a stop, has the keys; the stops are there after it
    page.evaluate(r"""window.kjTry.cells(['f(${1:a}, ${2:b})$0'])""")
    page.wait_for_timeout(150)
    keys.type("pr")
    for _ in range(30):  # JupyterLab gives a kernel a second to answer, and a busy one takes longer: asked again
        page.evaluate("window.kjLab.session.app.commands.execute('completer:invoke-notebook')")
        try:
            page.wait_for_selector(".jp-Completer:not(.lm-mod-hidden) .jp-Completer-item", timeout=6_000)
            break
        except Exception:
            continue
    else:
        return [*found, "JupyterLab's completions never came, to try the stops with"]
    keys.press("Tab")
    now = cell()
    check("Tab left a stop with completions open", now["stop"] == 1 and page.is_visible(".jp-Completer"), now)
    keys.press("Enter")
    now = cell()
    check("a completion taken ended the stops", now["stop"] == 1 and now["text"] not in ("f(pr, b)", "f(a, b)"), now)
    keys.press("Tab")
    now = cell()
    check("Tab after a completion didn't go on", now["stop"] == 2 and now["selected"] == ["b"], now)

    # at the cursor, in a block: its lines start as the cursor's does
    page.evaluate("""window.kjTry.cursor('for i in range(3):\\n    ', 'a = ${1:b}\\nc = ${2:d}$0')""")
    now = cell()
    check("at the cursor it isn't set in",
          now["text"] == "for i in range(3):\n    a = b\n    c = d" and now["selected"] == ["b"] and now["stop"] == 1, now)
    keys.press("ArrowRight")  # the cursor put elsewhere: no stops, and Tab is the editor's own again
    keys.press("ArrowDown")
    now = cell()
    check("moving the cursor away didn't end the stops", now["stop"] is None, now)

    # a figure's part, in the figure being drawn: the block is still empty, and its names are the notebook's
    page.evaluate("""window.kjTry.cursor('from kilojoule.schemdraw import thermo\\nwith fs.drawing() as d:\\n    ', '')""")
    page.evaluate("""async () => {
      const figures = window.kjLab.session.pages[2];
      const words = figures.node.querySelector("#words");
      words.value = "turbine shafts toplarge";
      words.dispatchEvent(new Event("input"));
    }""")
    page.wait_for_function("window.kjLab.session.pages[2].node.querySelector('#about').textContent.includes('thermo.Turbine(')")
    page.evaluate("window.kjLab.session.pages[2].node.querySelector('#cursor').click()")
    page.wait_for_function("window.kjTry.cell().text.includes('thermo.Turbine(')")
    now = cell()
    check("a figure's part isn't in the block alone",
          now["text"].startswith("from kilojoule.schemdraw import thermo\nwith fs.drawing() as d:\n    turbine = d.add(thermo.Turbine()")
          and now["selected"] == ["turbine"], now)
    return found


def view_problems(seen):
    """What's wrong with what `VIEWS` saw, as lines of text"""
    found = []
    if not seen["formulas"].endswith(" formulas"):
        found.append(f"the formulas' count reads {seen['formulas']!r}")
    if "Churchill" not in seen["shown"]:
        found.append(f"the formula shown starts {seen['shown']!r}")
    if not (seen["formulaCell"].startswith("%%kilojoule") and "churchill_bernstein(" in seen["formulaCell"]):
        found.append(f"the formula's cell is {seen['formulaCell'][:80]!r}")
    if not seen["snippets"].endswith(" snippets"):
        found.append(f"the snippets' count reads {seen['snippets']!r}")
    if "plt." not in seen["snippetCell"] or "${" in seen["snippetCell"]:
        found.append(f"the snippet's cell is {seen['snippetCell'][:80]!r}")
    if not seen["figures"].endswith(" parts"):
        found.append(f"the figures' count reads {seen['figures']!r}")
    if seen["room"] < 300:
        found.append(f"the figures opened {seen['room']} pixels high")
    if "fs.use_style()" not in seen["figureCell"] or "\nfs.tube(ax, " not in seen["figureCell"]:
        found.append(f"the figure's cell is {seen['figureCell'][:80]!r}")
    if not any("image/" in output for output in seen["figureOutputs"]):
        found.append(f"the figure's cell gave {seen['figureOutputs']}")
    return found


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(site):
    """A web server for the folder `site`, on a free port of this machine"""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def problems(cells):
    """What went wrong in a run notebook's cells, as lines of text"""
    found = []
    for number, cell in enumerate(cells, 1):
        if cell["cell_type"] != "code":
            continue
        if cell.get("execution_count") is None:
            found.append(f"cell {number} didn't run")
        for output in cell.get("outputs", []):
            if output["output_type"] == "error":
                found.append(f"cell {number}: {output['ename']}: {output['evalue']}")
            if output["output_type"] == "stream" and "Warning" in "".join(output["text"]):
                found.append(f"cell {number} warned: {''.join(output['text']).strip()[:200]}")
            text = "".join(output.get("data", {}).get("text/markdown", []))
            if "Math input error" in text:
                found.append(f"cell {number}: math that doesn't draw")
    return found


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--site", type=Path, default=ROOT / "dist" / "lite")
    parser.add_argument("--only", default="", help="notebooks with this in their names")
    parser.add_argument("--browser", default="chromium")
    parser.add_argument("--keep", type=Path, help="a folder for each notebook as it ran, and a picture of it")
    args = parser.parse_args()
    notebooks = sorted(f.name for f in (args.site / "files").glob("*.ipynb"))
    names = [name for name in notebooks if args.only in name]
    views = [app for app in ("lab", "notebooks") if args.only in ("", "views")]
    server = serve(args.site)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    failed = 0
    with sync_playwright() as playwright:
        browser = getattr(playwright, args.browser).launch()
        for name in names:
            page = browser.new_context(viewport={"width": 1200, "height": 1600}).new_page()
            page.set_default_timeout(900_000)
            start = time.monotonic()
            page.goto(f"{address}/lab/index.html?path={quote(name)}")
            page.wait_for_function("window.jupyterapp !== undefined")
            cells = page.evaluate(RUN)
            found = problems(cells)
            failed += bool(found)
            print(f"{'FAILED' if found else 'ok':7}{name} ({time.monotonic() - start:.0f} s)", flush=True)
            for line in found:
                print("       " + line)
            if args.keep:
                args.keep.mkdir(parents=True, exist_ok=True)
                (args.keep / name).write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4,
                                                          "nbformat_minor": 5}), encoding="utf-8")
                page.screenshot(path=args.keep / (Path(name).stem + ".png"))
            page.context.close()
        for app in views:
            page = browser.new_context(viewport={"width": 1500, "height": 1000}).new_page()
            page.set_default_timeout(600_000)
            start = time.monotonic()
            page.goto(f"{address}/{app}/index.html?path={quote(notebooks[0])}")
            try:
                found = view_problems(page.evaluate(VIEWS))
                found += stop_problems(page)
                found += property_problems(page)
                found += plot_problems(page)
                found += list_problems(page)
            except Exception as error:  # what it waited for and didn't see
                found = [str(error).splitlines()[0]]
            failed += bool(found)
            where = "JupyterLab" if app == "lab" else "Jupyter Notebook"
            print(f"{'FAILED' if found else 'ok':7}the views in {where} ({time.monotonic() - start:.0f} s)", flush=True)
            for line in found:
                print("       " + line)
            if args.keep:
                args.keep.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=args.keep / f"views in {app}.png")
            page.context.close()
        browser.close()
    server.shutdown()
    return 1 if failed or not (names or views) else 0


if __name__ == "__main__":
    sys.exit(main())
