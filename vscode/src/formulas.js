// @ts-check
// The Formulas view
"use strict";

const vscode = require("vscode");
const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");

const SEARCH = `<details id="narrow">
      <summary>Narrow the list</summary>
      <div id="choices"></div>
      <form id="value" class="line" title="Keep the formulas whose range admits a value">
        <select id="symbol" aria-label="Symbol"></select>
        <input id="amount" type="text" placeholder="2e4" aria-label="Value" autocomplete="off">
        <input id="units" type="text" placeholder="units" aria-label="Units" autocomplete="off" spellcheck="false">
        <button type="submit" class="secondary">Add</button>
      </form>
    </details>
    <div id="given"></div>`;
const USE = `<div class="line checks">
        <label title="An argument on each line, with what it is and its units"><input id="comments" type="checkbox"> Comments</label>
        <label title="Start a new cell with %%showcalc, so running it shows the calculation"><input id="showcalc" type="checkbox"> <code>%%showcalc</code></label>
      </div>`;

class Formulas extends View {
  /** @param {vscode.ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, { id: "formulas", title: "Formulas", placeholder: "Nusselt cylinder, view factor, fin…", search: SEARCH, use: USE });
  }

  defaults() {
    const config = vscode.workspace.getConfiguration("kilojoule.insert");
    return { comments: config.get("comments"), showcalc: config.get("showcalc") };
  }

  /** @param {any} state */
  find(state) {
    return this.kilojoule.ask("formulas.find", state);
  }

  /** @param {string} id */
  async show(id) {
    const formula = await this.kilojoule.ask("formulas.show", { id });
    const [head, tail, ...captions] = await Promise.all(
      [formula.head, formula.tail, ...formula.figures.map((f) => f.caption)].map(draw));
    return { ...formula, head, tail, figures: formula.figures.map((f, i) => ({ ...f, caption: captions[i] })) };
  }

  /** @param {{where: "cell" | "cursor", call: any, showcalc: boolean}} message */
  async insert({ where, call, showcalc }) {
    const place = this.place(where);
    if (!place) return;
    const code = await this.kilojoule.ask("formulas.call", { ...call, showcalc: showcalc && (!place.cursor || place.emptyCell) });
    if (place.cursor) await insertAtCursor(place.cursor, code.snippet);
    else if (place.editor) await insertCells(place.editor, [code]);
  }

  /** @param {{call: any, button: string}} message */
  async copy({ call, button }) {
    if (button !== "python") return (await this.kilojoule.ask("formulas.call", call)).text;
    const { id, target, options } = call;
    return (await this.kilojoule.ask("formulas.python", { id, target, options })).text;
  }
}

module.exports = { Formulas };
