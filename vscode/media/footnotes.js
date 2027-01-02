// @ts-check
// Footnotes in a notebook's Markdown, which neither VS Code nor JupyterLab
// has: they show [^name] as it's written, and take a note of one word for a
// link's address. This writes them out as a %%kilojoule cell's are
// (kilojoule/_showcalc/notes.py): a mark, and the notes listed at the end of
// the cell the mark is in. A note can be in any of the notebook's Markdown
// cells.
//
// What's a note is what's one in the PDF, which pandoc reads; the exports have
// the same rules (kilojoule/export/_pdf.py, _footnotes.py), and
// tests/footnotes.json has cases for both. A note starts where a paragraph
// can. It goes on to a blank line, and past one while the lines are indented
// by four more spaces. A name written twice in a cell has the second note.
//
// JupyterLab's extension (jupyterlab/static/remoteEntry.js) uses what's
// exported here. activate() is for VS Code: it runs in the notebook's own
// page, beside VS Code's Markdown renderer.

/** @typedef {"symbols" | "letters" | "numbers"} Marks kiloJoule's display.note_marks */
/** @typedef {{ kind: "text" | "code" | "note", name: string, text: string }} Piece */
/** @typedef {{ id?: string, text?: string, notes?: Map<string, string> }} Place a Markdown cell, by its text, or an
 * output, by its ID, and the notes written in it */

const SINGLE = [..."†‡§¶‖"];
const SYMBOLS = [...SINGLE, ...SINGLE.slice(0, 4).map((s) => s + s)];
const RULE = '<hr width="25%" align="left">';

const NOTE = /^[ \t]*\[\^([^\][\s^]+)\]:[ \t]*(.*)$/;
const QUOTE = /^(?: {0,3}> ?)+/;
const FENCE = /^[ \t]*(`{3,}(?=[^`]*$)|~{3,})/;
const HEADING = /^ {0,3}#{1,6}(?:\s|$)/;
const ITEM = /^\s*(?:[-*+]|\d+[.)])\s+/;
/** a mark, or code or math, which has none */
const MARK = new RegExp([
  /(?<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)\k<ticks>(?!`)/,
  /\$\$.*?\$\$|(?<![\\$])\$(?![\s$])(?:\\.|(?!\n[ \t]*\n)[^\\$])+?(?<!\s)\$(?![\d$])/,
  /\\begin\{(?<env>[a-z]+\*?)\}.*?\\end\{\k<env>\}/,
  /(?<!\\)\[\^(?<name>[^\][\s^]+)\]/,
].map((part) => part.source).join("|"), "gs");
/** a note that isn't a line of text: it has more than one paragraph, or a list, a table, code or an equation */
const LONG = /\n[ \t]*\n|^[ \t]*(?:[-*+>#]\s|\d+[.)]\s|\||```|~~~|\$\$|\\begin\{)/m;

/** a, b, …, z, aa, ab, … @param {number} n from 1 @returns {string} */
const letters = (n) => (n > 26 ? letters(Math.floor((n - 1) / 26)) : "") + String.fromCharCode(97 + ((n - 1) % 26));

/** The mark of a cell's note @param {number} n from 1 @param {Marks} marks */
export const mark = (n, marks) =>
  marks === "numbers" ? `${n}` : marks === "letters" ? letters(n) : SYMBOLS[n - 1] ?? letters(n - SYMBOLS.length);

/** A text whose lines end as they do everywhere but on Windows @param {string} text */
const unix = (text) => text.replace(/\r\n?/g, "\n");

/** The columns a line is indented by @param {string} line */
const indented = (line) => {
  let columns = 0;
  for (const c of /** @type {RegExpExecArray} */ (/^[ \t]*/.exec(line))[0]) columns += c === "\t" ? 4 - (columns % 4) : 1;
  return columns;
};

/** A cell's Markdown in pieces, each some whole lines of it @param {string} text @returns {Piece[]} */
export function read(text) {
  const lines = unix(text).split("\n");
  const bare = lines.map((line) => line.replace(QUOTE, ""));
  /** @type {Piece[]} */
  const pieces = [];
  let [fence, item, free] = ["", false, true]; // free: whether a paragraph can start on this line
  for (let n = 0; n < lines.length; ) {
    const line = bare[n];
    const [blank, indent] = [!line.trim(), indented(line)];
    /** @type {"text" | "code"} */
    let kind = "text";
    let ended = false;
    const start = free && !fence && (indent < 4 || item) ? NOTE.exec(line) : null;
    if (start) {
      let end = n + 1;
      for (let k = n + 1, gap = false; k < lines.length; k++) {
        if (!bare[k].trim()) gap = true;
        else if (indented(bare[k]) < indent + 4 && (gap || NOTE.test(bare[k]))) break;
        else [end, gap] = [k + 1, false];
      }
      const rest = bare.slice(n + 1, end).map((more) => " ".repeat(Math.max(indented(more) - indent - 4, 0)) + more.replace(/^[ \t]+/, ""));
      const note = [start[2], ...rest].join("\n").trim();
      if (note) {
        pieces.push({ kind: "note", name: start[1], text: note });
        n = end;
        continue;
      }
    }
    const opened = FENCE.exec(line);
    if (fence) {
      kind = "code";
      const closing = line.trim();
      if (closing.startsWith(fence) && [...closing].every((c) => c === fence[0])) [fence, ended] = ["", true];
    } else if (free && !blank && indent >= 4 && !item) [kind, ended] = ["code", true];
    else if (opened) [kind, fence] = ["code", opened[1]];
    else if (ITEM.test(line)) item = true;
    else if (free && !blank && indent < 2) item = false;
    free = blank || ended || HEADING.test(line);
    const last = pieces.at(-1);
    if (last?.kind === kind) last.text += `\n${lines[n]}`;
    else pieces.push({ kind, name: "", text: lines[n] });
    n++;
  }
  return pieces;
}

/** The notes written in a cell's Markdown, by name @param {string} text @returns {Map<string, string>} */
export const written = (text) =>
  new Map(text.includes("[^") ? read(text).filter(({ kind }) => kind === "note").map(({ name, text }) => [name, text]) : []);

/** The note for a mark in one of the notebook's cells: the cell's own, or
 * else the next one below, or else the nearest one above
 * @param {Place[]} places the notebook's, in order @param {number} at the mark's @param {string} name */
export function nearest(places, at, name) {
  const below = places.slice(Math.max(at, 0));
  const above = places.slice(0, Math.max(at, 0)).reverse();
  return [...below, ...above].find(({ notes }) => notes?.has(name))?.notes?.get(name);
}

/** A note as Markdown, after its mark, and whether it's a line of text @param {string} before @param {string} note */
function small(before, note) {
  const long = LONG.exec(note);
  if (!long) return { text: `<small>${before}${note}</small>`, short: true };
  return { text: `<small>\n\n${before}${long.index ? "" : "\n\n"}${note}\n\n</small>`, short: false };
}

/** A cell's Markdown with its footnotes' marks written out and the notes
 * listed at its end. A note with no mark in the cell is shown where it is, as
 * it's written, and so is a mark with no note
 * @param {string} text @param {Marks} marks
 * @param {(name: string) => string | undefined} note gives the note of a name that has none in the cell
 * @param {string} [open] the tag before a mark in the text */
export function draw(text, marks, note = () => undefined, open = "<sup>") {
  if (!text.includes("[^")) return text;
  const pieces = read(text);
  const own = new Map(pieces.filter(({ kind }) => kind === "note").map((p) => [p.name, p.text]));
  // a %%kilojoule cell's output can have some listed already
  const before = Math.max(0, ...[...text.matchAll(/<small data-kilojoule-note="(\d+)">/g)].map((m) => Number(m[1])));
  /** @type {Map<string, string>} */
  const listed = new Map();
  const put = (/** @type {any[]} */ ...found) => {
    const { name } = found.at(-1);
    const its = name && (own.get(name) ?? note(name));
    if (!its) return found[0];
    if (!listed.has(name)) listed.set(name, its);
    return `${open}${mark(before + 1 + [...listed.keys()].indexOf(name), marks)}</sup>`;
  };
  const marked = pieces.map((p) => (p.kind === "text" ? { ...p, text: p.text.replace(MARK, put) } : p));
  if (!listed.size && !own.size) return text;
  let shown = marked.filter((p) => p.kind !== "note" || !listed.has(p.name))
    .map((p) => (p.kind === "note" ? small(`\\[^${p.name}]: `, p.text).text : p.text)).join("\n").trimEnd();
  if (!listed.size) return shown;
  let line = before > 0; // whether a line of text is just above, in the list
  if (!before) shown += `\n\n${RULE}`;
  [...listed.values()].forEach((its, i) => {
    const { text, short } = small(`<sup>${mark(before + 1 + i, marks)}</sup> `, its);
    shown += `${line && short ? "<br>\n" : "\n\n"}${text}`;
    line = short;
  });
  return `${shown.replace(/^\n+/, "")}\n`;
}

/** The tag of a mark in VS Code, where a heading's address is made of all that's written in it */
const OPEN = '<sup class="kilojoule-note">';
const MARKED = new RegExp(`${OPEN}([^<]+)</sup>`, "y");

/** @param {any} context VS Code's, for a notebook renderer */
export async function activate(context) {
  const markdown = await context.getRenderer("vscode.markdown-it-renderer");
  if (!markdown) return;
  /** @type {Marks} */
  let marks = "symbols";
  /** @type {Place[]} what src/footnotes.js sends: the notebook's places with a footnote, in order */
  let places = [];
  const write = (/** @type {string} */ text, /** @type {string | undefined} */ id) => {
    if (!text.includes("[^")) return text;
    const output = places.findIndex((place) => place.id !== undefined && place.id === id);
    const at = output < 0 ? places.findIndex((place) => place.text === unix(text)) : output;
    return draw(text, marks, (name) => nearest(places, at, name), OPEN);
  };
  markdown.extendMarkdownIt((/** @type {any} */ md) => {
    // a mark is a piece with nothing written in it, so it's not in its heading's address
    md.inline.ruler.before("html_inline", "kilojoule_note_mark", (/** @type {any} */ state, /** @type {boolean} */ silent) => {
      MARKED.lastIndex = state.pos;
      const found = MARKED.exec(state.src);
      if (!found) return false;
      if (!silent) state.push("kilojoule_note_mark", "", 0).meta = found[1];
      state.pos += found[0].length;
      return true;
    });
    md.renderer.rules.kilojoule_note_mark = (/** @type {any[]} */ tokens, /** @type {number} */ i) => `<sup>${tokens[i].meta}</sup>`;
    const render = md.render;
    md.render = (/** @type {string} */ text, /** @type {any} */ env, /** @type {any[]} */ ...rest) =>
      render.call(md, write(text, env?.outputItem?.id), env, ...rest);
  });

  /** @type {Map<HTMLElement, { item: any, as: string }>} what's drawn that has a footnote, by the element it's in */
  const drawn = new Map();
  const render = markdown.renderOutputItem;
  markdown.renderOutputItem = (/** @type {any} */ item, /** @type {HTMLElement} */ element, /** @type {any[]} */ ...rest) => {
    const text = item.text();
    if (text.includes("[^")) drawn.set(element, { item, as: write(text, item.id) });
    else drawn.delete(element);
    return render.call(markdown, item, element, ...rest);
  };
  context.onDidReceiveMessage?.((/** @type {{ marks: Marks, places: Place[] }} */ message) => {
    marks = message.marks;
    places = message.places.map(({ id, text = "" }) => (id === undefined ? { text: unix(text), notes: written(text) } : { id }));
    for (const [element, { item, as }] of drawn) {
      if (!element.isConnected) drawn.delete(element);
      else if (write(item.text(), item.id) !== as) markdown.renderOutputItem(item, element);
    }
  });
  context.postMessage?.({ type: "ready" });
}
