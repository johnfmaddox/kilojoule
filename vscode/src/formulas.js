// @ts-check
// The Formulas view
"use strict";

const vscode = require("vscode");
const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");
const { PAGES } = require("../media/skeleton");

class Formulas extends View {
  /** @param {vscode.ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, PAGES.formulas);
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
