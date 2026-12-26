// @ts-check
// The Snippets view: code to start from
"use strict";

const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");

const USE = `<div class="line checks">
        <label id="withExample" title="Put a cell that defines the example's values first, so it runs as it is"><input id="example" type="checkbox"> With example data</label>
      </div>`;

class Snippets extends View {
  /** @param {import("vscode").ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, { id: "snippets", title: "Snippets", placeholder: "plot, table, solve…", search: "", use: USE });
  }

  /** @param {any} state */
  find(state) {
    return this.kilojoule.ask("snippets.find", state);
  }

  /** @param {string} id */
  async show(id) {
    const snippet = await this.kilojoule.ask("snippets.show", { id });
    const [head, output, code, tail] = await Promise.all(
      [snippet.head, snippet.output ?? "", snippet.code, snippet.tail].map(draw));
    return { ...snippet, head, output, code, tail };
  }

  /** @param {{where: "cell" | "cursor", id: string, example: boolean}} message */
  async insert({ where, id, example }) {
    const place = this.place(where);
    if (!place) return;
    // in among other code it's one piece, with no %%showcalc line
    const cursor = !!place.cursor && !place.emptyCell;
    const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cursor, cells: this.target.cells });
    if (cursor && place.cursor) await insertAtCursor(place.cursor, cells[0].snippet);
    else if (place.editor) await insertCells(place.editor, cells);
  }

  /** @param {{id: string, example: boolean}} message */
  async copy({ id, example }) {
    const { cells } = await this.kilojoule.ask("snippets.insert", { id, example, cells: this.target.cells });
    return cells.map((cell) => cell.text).join("\n\n");
  }
}

module.exports = { Snippets };
