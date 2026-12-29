// @ts-check
// Runs in the notebook's own page, beside VS Code's Markdown renderer, which
// has no footnotes: it shows [^name] as it's written, and takes a note of one
// word for a link's address. This draws them as a %%kilojoule cell's are
// (kilojoule/_showcalc/notes.py): a mark, and the notes listed at the end.
//
// What's a note is what's one in the PDF, which pandoc reads: [^name]: starts
// it, on a line with no text just above. It goes on to a blank line, and past
// one while the lines are indented by 4 spaces. A name written twice has the
// second note.

/** @typedef {"symbols" | "letters" | "numbers"} Marks kiloJoule's display.note_marks */
/** @typedef {{ notes: Map<string, string>, used: string[] }} Found a text's notes, by name, and
 * the names it has marks for, in order */

const SINGLE = [..."†‡§¶‖"];
const SYMBOLS = [...SINGLE, ...SINGLE.slice(0, 4).map((s) => s + s)];
const NOTE = /^\[\^([^\s[\]^]+)\]:[ \t]*(.*)$/;
const MARK = /\[\^([^\s[\]^]+)\]/y;

/** a, b, …, z, aa, ab, … @param {number} n from 1 @returns {string} */
const letters = (n) => (n > 26 ? letters(Math.floor((n - 1) / 26)) : "") + String.fromCharCode(97 + ((n - 1) % 26));

/** The mark of a text's note @param {number} n from 1 @param {Marks} marks */
export const mark = (n, marks) =>
  marks === "numbers" ? `${n}` : marks === "letters" ? letters(n) : SYMBOLS[n - 1] ?? letters(n - SYMBOLS.length);

/** Add footnotes to a Markdown parser
 * @param {any} md markdown-it @param {() => Marks} marks the kind of marks, when it's drawn */
export function extend(md, marks) {
  /** @param {any} env what markdown-it keeps for the text it's drawing @returns {Found} */
  const found = (env) => (env.kilojouleNotes ??= { notes: new Map(), used: [] });

  // before a link's address, [name]: address, which would take a note of one word
  md.block.ruler.before("reference", "kilojoule_note", (/** @type {any} */ state, /** @type {number} */ first, /** @type {number} */ end, /** @type {boolean} */ silent) => {
    const indent = (/** @type {number} */ n) => state.sCount[n] - state.blkIndent;
    const line = (/** @type {number} */ n) => state.src.slice(state.bMarks[n] + state.tShift[n], state.eMarks[n]);
    const start = indent(first) < 4 && NOTE.exec(line(first));
    if (!start) return false;
    let next = first + 1;
    for (let blank = false, n = next; n < end; n++) {
      if (state.isEmpty(n)) blank = true;
      else if (indent(n) < (blank ? 4 : 0) || (indent(n) < 4 && NOTE.test(line(n)))) break;
      else [next, blank] = [n + 1, false];
    }
    const text = `${start[2]}\n${state.getLines(first + 1, next, state.blkIndent + 4, false)}`.trim();
    if (!text) return false;
    if (silent) return true;
    found(state.env).notes.set(start[1], text);
    const token = state.push("kilojoule_note", "", 0);
    token.meta = { name: start[1], text };
    token.map = [first, next];
    state.line = next;
    return true;
  });

  md.inline.ruler.before("link", "kilojoule_note_mark", (/** @type {any} */ state, /** @type {boolean} */ silent) => {
    MARK.lastIndex = state.pos;
    const name = MARK.exec(state.src)?.[1];
    const { notes, used } = found(state.env);
    if (!name || !notes.has(name)) return false;
    if (!silent) {
      if (!used.includes(name)) used.push(name);
      state.push("kilojoule_note_mark", "", 0).meta = { n: used.indexOf(name) + 1 };
    }
    state.pos = MARK.lastIndex;
    return true;
  });
  md.renderer.rules.kilojoule_note_mark = (/** @type {any[]} */ tokens, /** @type {number} */ i) => `<sup>${mark(tokens[i].meta.n, marks())}</sup>`;

  // once the text is read, the notes it has marks for are listed at its end.
  // One with no mark is shown where it is, as it's written: the PDF leaves it out
  md.core.ruler.push("kilojoule_notes", (/** @type {any} */ state) => {
    const { notes, used } = found(state.env);
    if (state.inlineMode || !notes.size) return;
    // (a note has no notes of its own, nor does it in the PDF)
    const env = () => ({ ...state.env, kilojouleNotes: undefined });
    const draw = (/** @type {string} */ before, /** @type {string} */ text) => {
      const [first, , ...more] = md.parse(text, env());
      if (first?.type === "paragraph_open" && more.length === 1) return { html: before + md.renderInline(text, env()), short: true };
      const html = md.render(text, env());
      return { html: html.startsWith("<p>") ? `<p>${before}${html.slice(3)}` : before + html, short: false };
    };
    const shown = (/** @type {string} */ html) => Object.assign(new state.Token("html_block", "", 0), { content: html });
    state.tokens = state.tokens.flatMap((/** @type {any} */ token) => {
      if (token.type !== "kilojoule_note") return [token];
      const { name, text } = token.meta;
      if (used.includes(name)) return [];
      const { html, short } = draw(md.utils.escapeHtml(`[^${name}]: `), text);
      return [shown(short ? `<p>${html}</p>\n` : `${html}\n`)];
    });
    if (!used.length) return;
    let list = '<hr width="25%" align="left">\n';
    let open = false; // a paragraph, of notes that are a line each
    used.forEach((name, i) => {
      const { html, short } = draw(`<sup>${mark(i + 1, marks())}</sup> `, notes.get(name) ?? "");
      list += `${open ? (short ? "<br>\n" : "</p>\n") : ""}${short && !open ? "<p>" : ""}<small>${html}</small>`;
      open = short;
    });
    state.tokens.push(shown(`${list}${open ? "</p>" : ""}\n`));
  });
}

/** @param {any} context VS Code's, for a notebook renderer */
export async function activate(context) {
  const markdown = await context.getRenderer("vscode.markdown-it-renderer");
  if (!markdown) return;
  /** @type {Marks} */
  let marks = "symbols";
  markdown.extendMarkdownIt((/** @type {any} */ md) => extend(md, () => marks));

  /** @type {Map<HTMLElement, any>} what's drawn that can have a note, by the element it's in */
  const drawn = new Map();
  const render = markdown.renderOutputItem;
  markdown.renderOutputItem = (/** @type {any} */ item, /** @type {HTMLElement} */ element, /** @type {any[]} */ ...rest) => {
    if (item.text().includes("[^")) drawn.set(element, item);
    else drawn.delete(element);
    return render.call(markdown, item, element, ...rest);
  };
  context.onDidReceiveMessage?.((/** @type {{ marks: Marks }} */ message) => {
    if (message.marks === marks) return;
    marks = message.marks;
    for (const [element, item] of drawn) {
      if (element.isConnected) markdown.renderOutputItem(item, element);
      else drawn.delete(element);
    }
  });
  context.postMessage?.({ type: "ready" });
}
