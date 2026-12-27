// @ts-check
// The Figures view: what a schematic or a cycle diagram is drawn with
"use strict";

const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");
const { PAGES } = require("../media/skeleton");

class Figures extends View {
  /** @param {import("vscode").ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, PAGES.figures);
  }

  /** @param {any} state */
  find(state) {
    return this.kilojoule.ask("figures.find", state);
  }

  /** @param {string} id */
  async show(id) {
    const part = await this.kilojoule.ask("figures.show", { id });
    const [head, code] = await Promise.all([part.head, part.code].map(draw));
    return { ...part, head, code };
  }

  /** @param {{where: "cell" | "cursor", id: string}} message */
  async insert({ where, id }) {
    const place = this.place(where);
    if (!place) return;
    // among other code it's the part alone, for the figure being drawn there
    const whole = where === "cell" || place.emptyCell;
    const { cells } = await this.kilojoule.ask("figures.insert", { id, whole, cells: this.target.cells });
    if (place.cursor) await insertAtCursor(place.cursor, cells[0].snippet);
    else if (place.editor) await insertCells(place.editor, cells);
  }

  /** @param {{id: string}} message */
  async copy({ id }) {
    const { cells } = await this.kilojoule.ask("figures.insert", { id, whole: false, cells: this.target.cells });
    return cells[0].text;
  }
}

module.exports = { Figures };
