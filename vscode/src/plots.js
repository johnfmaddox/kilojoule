// @ts-check
// The Plots view: a fluid's property diagrams, a property against
// temperature, and the snippets that plot; one drawn from what's typed is
// drawn in the view first
"use strict";

const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");
const { PAGES } = require("../media/skeleton");

class Plots extends View {
  /** @param {import("vscode").ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, PAGES.plots);
  }

  /** @param {any} state */
  find(state) {
    return this.kilojoule.ask("plots.find", state);
  }

  /** @param {string} id */
  async show(id) {
    const plot = await this.kilojoule.ask("plots.show", { id });
    const [head, code, tail, output] = await Promise.all([plot.head, plot.code, plot.tail, plot.output].map(draw));
    return { ...plot, head, code, tail, output };
  }

  /** What the page asks besides: the plot drawn from what's typed @param {{what: string, id: string, values: object}} message */
  answer({ what, id, values }) {
    if (what !== "draw") throw new Error(`The Plots view has no ${what}.`);
    return this.kilojoule.ask("plots.draw", { id, values });
  }

  /** @param {{where: "cell" | "cursor", id: string, values: object, example: boolean}} message */
  async insert({ where, id, values, example }) {
    const place = this.place(where);
    if (!place) return;
    // in among other code it's one piece
    const cursor = !!place.cursor && !place.emptyCell;
    const { cells } = await this.kilojoule.ask("plots.code", { id, values, example, cursor, cells: this.target.cells });
    if (place.cursor) await insertAtCursor(place.cursor, cells.map((c) => c.snippet).join("\n\n"));
    else if (place.editor) await insertCells(place.editor, cells);
  }

  /** @param {{id: string, values: object, example: boolean}} message */
  async copy({ id, values, example }) {
    const { cells } = await this.kilojoule.ask("plots.code", { id, values, example, cells: this.target.cells });
    return cells.map((c) => c.text).join("\n\n");
  }
}

module.exports = { Plots };
