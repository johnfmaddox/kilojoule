// @ts-check
// The Properties view: the substances and materials kiloJoule has properties
// for, a state of one looked up in the view, and the code for the notebook
"use strict";

const vscode = require("vscode");
const { insertAtCursor, insertCells } = require("./notebook");
const { View, draw } = require("./view");
const { PAGES } = require("../media/skeleton");

class Properties extends View {
  /** @param {vscode.ExtensionContext} context @param {import("./view").Session} session */
  constructor(context, session) {
    super(context, session, PAGES.properties);
  }

  defaults() {
    return { magic: vscode.workspace.getConfiguration("kilojoule.insert").get("magic") };
  }

  /** @param {any} state */
  find(state) {
    return this.kilojoule.ask("properties.find", state);
  }

  /** @param {string} id */
  async show(id) {
    const item = await this.kilojoule.ask("properties.show", { id });
    const [head, tail] = await Promise.all([item.head, item.tail].map(draw));
    return { ...item, head, tail };
  }

  /** What the page asks besides: a state looked up @param {{what: string, id: string, model: string, given: any[]}} message */
  async answer({ what, id, model, given }) {
    if (what !== "state") throw new Error(`The Properties view has no ${what}.`);
    const told = await this.kilojoule.ask("properties.state", { id, model, given });
    return { ...told, source: await draw(told.source) };
  }

  /** @param {{where: "cell" | "cursor", id: string, model: string, what: string, given: any[], find: string, magic: boolean}} message */
  async insert({ where, ...call }) {
    const place = this.place(where);
    if (!place) return;
    // among other code a lookup is its lines alone, with no %%kilojoule line
    const code = await this.code({ ...call, magic: call.magic && (!place.cursor || place.emptyCell) });
    if (place.cursor) await insertAtCursor(place.cursor, code.snippet);
    else if (place.editor) await insertCells(place.editor, [code]);
  }

  /** @param {any} call */
  async copy(call) {
    return (await this.code({ ...call, magic: false })).text;
  }

  /** @param {{id: string, model: string, what: string, given: any[], find: string, magic: boolean}} call */
  code({ id, model, what, given, find, magic }) {
    return this.kilojoule.ask("properties.code", { id, model, what, given, find, magic: what === "lookup" && magic, cells: this.target.cells });
  }
}

module.exports = { Properties };
