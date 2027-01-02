// @ts-check
// Runs in the notebook's own page, beside VS Code's Markdown renderer. VS Code
// starts each block of equations again from (1). This numbers them through the
// notebook: src/equations.js sends the notebook's equations in order, and each
// output's or Markdown cell's count starts where the one before it ended.
//
// kiloJoule numbers labeled equations itself, 1, 2, …, with a comment beside
// each number that names the label. Here a labeled equation is counted with
// the others, and what refers to it shows the number it gets.

/** @typedef {{ id?: string, text: string }} Piece an output or a Markdown cell with numbered equations */
/** @typedef {{ count: number, labels: { label: string, index: number }[] }} Scan how many numbers a
 * text has, and which of them (from 0) are its labeled equations' */

// a block goes on from the one before it. The counts are KaTeX's: for the
// numbers seen, and for the ones a screen reader reads. An equation shown
// again has the number it had
const STYLE = `#preview .katex-block { counter-reset: none; }
#preview [data-kilojoule-number]::before { counter-increment: none; content: attr(data-kilojoule-number); }`;
const from = (/** @type {number} */ n) => `katexEqnNo ${n} mmlEqnNo ${n}`;

// kiloJoule's numbers, as kilojoule/_showcalc/labels.py writes them: an
// equation's, a reference in text, and one in the math of the solver's steps
const TAG = /\\tag\{[^{}]*\}[ \t]*%kilojoule-label\{([^{}\s]+)\}/g;
const BLOCK = /\\begin\{(align|alignat|gather|equation)(\*?)\}/g; // what KaTeX numbers
const REFERENCE = /<!--kilojoule-(eqref|ref)\{([^{}\s]+)\}-->(.*?)<!--\/kilojoule-\1-->/gs;
const STEP = /%kilojoule-eqref\{([^{}\s]+)\}\s*\\text\{(\(\d+\))\}/g;
// and a reference as it's written, in a Markdown cell
const WRITTEN = /\\(eqref|ref)\{(eq:[^{}\s]+)\}/y;

/** A text's labeled equations: where each one's tag is, where its block
 * begins, and the block up to the tag, whose last number is the equation's
 * (the lines after it can have numbers of their own). One in a block without
 * numbers (`align*`) isn't among them: it keeps kiloJoule's number
 * @param {string} text */
export function labeled(text) {
  return [...text.matchAll(TAG)].flatMap((tag) => {
    const block = [...text.slice(0, tag.index).matchAll(BLOCK)].at(-1);
    if (!block || block[2]) return [];
    const upTo = `${text.slice(block.index, tag.index)}\\end{${block[1]}}`;
    return [{ label: tag[1], at: tag.index, after: tag.index + tag[0].length, begin: block.index, upTo }];
  });
}

/** The numbers of the labeled equations, and those of each shown element:
 * where its count starts, and which of its equations were shown before, with
 * the number they had
 * @param {Piece[]} pieces the notebook's, in order
 * @param {Piece[]} shown the elements', from the top down
 * @param {(text: string) => Scan} scan */
export function numbering(pieces, shown, scan) {
  /** @type {Map<string, number>} */
  const numbers = new Map();
  const count = (/** @type {number} */ start, /** @type {Piece} */ { text }, listed = true) => {
    const { count, labels } = scan(text);
    /** @type {Map<number, number>} */
    const again = new Map();
    for (const { label, index } of labels) {
      const number = numbers.get(label);
      if (number === undefined) numbers.set(label, start + index + 1 - again.size);
      else if (listed) again.set(index, number);
    }
    return { start, again, end: start + count - again.size };
  };
  let end = 0;
  const at = pieces.map((piece) => {
    const counted = count(end, piece);
    end = counted.end;
    return counted;
  });

  const taken = new Set();
  const place = (/** @type {(piece: Piece) => boolean} */ same) => {
    const i = pieces.findIndex((piece, k) => !taken.has(k) && same(piece));
    if (i >= 0) taken.add(i);
    return i;
  };
  // an output is known by its ID. A Markdown cell is known by its text, and
  // the first of two alike is the upper one
  const places = shown.map(({ id }) => place((p) => p.id !== undefined && p.id === id));
  shown.forEach(({ text }, k) => {
    if (places[k] < 0) places[k] = place((p) => p.id === undefined && p.text === text);
  });
  end = 0;
  const elements = shown.map((piece, k) => {
    // one the list doesn't have yet (just run, or being edited) follows the one above it
    const counted = places[k] < 0 ? count(end, piece, false) : at[places[k]];
    end = counted.end;
    return counted;
  });
  return { numbers, elements };
}

/** Have the Markdown renderer leave a labeled equation's number to the count,
 * and mark the references, for `refer` to fill in
 * @param {any} md */
export function extend(md) {
  const mark = (/** @type {string} */ kind, /** @type {string} */ label, /** @type {string} */ written) => {
    const [name, text] = [label, written].map(md.utils.escapeHtml);
    return `<span data-kilojoule-${kind}="${name}" data-written="${text}">${text}</span>`;
  };
  md.inline.ruler.before("escape", "kilojoule_reference", (/** @type {any} */ state, /** @type {boolean} */ silent) => {
    WRITTEN.lastIndex = state.pos;
    const found = WRITTEN.exec(state.src);
    if (!found) return false;
    if (!silent) state.push("html_inline", "", 0).content = mark(found[1], found[2], found[0]);
    state.pos += found[0].length;
    return true;
  });

  const render = md.render;
  md.render = (/** @type {string} */ text, /** @type {any[]} */ ...rest) => {
    if (!text.includes("kilojoule-")) return render.call(md, text, ...rest);
    for (const { at, after } of labeled(text).reverse()) text = text.slice(0, at) + text.slice(after);
    text = text.replace(REFERENCE, (_, kind, label, written) => mark(kind, label, written));
    // KaTeX passes no marks on: a word holds a step's place until it's drawn
    /** @type {string[][]} */
    const steps = [];
    text = text.replace(STEP, (_, label, written) => `\\text{kJstep${steps.push([label, written]) - 1}kJ}`);
    const html = render.call(md, text, ...rest);
    if (!steps.length) return html;
    const fill = (/** @type {string} */ part, /** @type {(step: string[]) => string} */ as) =>
      part.replace(/kJstep(\d+)kJ/g, (_, k) => as(steps[k]));
    // (the LaTeX that KaTeX keeps beside the math is text only)
    const source = html.replace(/<annotation\b.*?<\/annotation>/gs, (/** @type {string} */ part) => fill(part, ([, written]) => written));
    return fill(source, ([label, written]) => mark("eqref", label, written));
  };
}

/** Write the labels' numbers where a drawn text refers to them. A label the
 * notebook doesn't number is left as it was written
 * @param {ParentNode} preview @param {Map<string, number>} numbers */
export function refer(preview, numbers) {
  for (const span of preview.querySelectorAll("[data-kilojoule-eqref], [data-kilojoule-ref]")) {
    const label = span.getAttribute("data-kilojoule-eqref");
    const number = numbers.get(label ?? span.getAttribute("data-kilojoule-ref") ?? "");
    const text = number === undefined ? span.getAttribute("data-written") : label === null ? `${number}` : `(${number})`;
    if (span.textContent !== text) span.textContent = text;
  }
}

/** Put the number of a step with several rows (an `aligned` in a `gather`)
 * beside the first of them. KaTeX has it at their middle, and `aligned` takes
 * no `[t]` there
 * @param {ParentNode} preview */
export function raise(preview) {
  const rows = (/** @type {Element | null | undefined} */ column) => [...(column?.querySelector(".vlist")?.children ?? [])];
  for (const tags of preview.querySelectorAll(".katex-html > .tag")) {
    const columns = tags.previousElementSibling?.querySelector(".mtable")?.children ?? [];
    if (columns.length !== 1) continue; // a `gather` has one
    const lines = rows(columns[0]);
    rows(tags).forEach((row, i) => {
      const number = /** @type {HTMLElement | null} */ (row.querySelector(".eqn-num"));
      let step = lines[i]?.lastElementChild;
      while (step?.childElementCount === 1 && !step.matches(".mtable")) step = step.firstElementChild;
      if (!number || !step?.matches(".mtable")) return;
      // KaTeX places a row by its `top`, from a strut's height above the middle
      const first = /** @type {HTMLElement | undefined} */ (rows(step)[0]);
      const strut = /** @type {HTMLElement | null | undefined} */ (first?.querySelector(".pstrut"));
      const up = parseFloat(first?.style.top ?? "") + parseFloat(strut?.style.height ?? "");
      if (up < 0) Object.assign(number.style, { position: "relative", top: `${up}em` });
    });
  }
}

/** @param {any} context VS Code's, for a notebook renderer */
export async function activate(context) {
  const markdown = await context.getRenderer("vscode.markdown-it-renderer");
  if (!markdown) return;

  const template = document.createElement("template");
  template.classList.add("markdown-style"); // VS Code copies these into each output
  const style = document.createElement("style");
  style.textContent = STYLE;
  template.content.append(style);
  document.head.append(template);

  /** @type {any} */
  let md;
  markdown.extendMarkdownIt((/** @type {any} */ it) => {
    md = it;
    extend(md);
  });
  const count = (/** @type {string} */ text) => {
    if (!text.includes("\\begin{")) return 0;
    // drawn as an output is: others' additions to the renderer look at the item (VS Code's own, for a cell's attachments)
    const outputItem = { id: "", mime: "text/markdown", metadata: {}, text: () => text };
    return md.render(text, { outputItem }).split('class="eqn-num"').length - 1;
  };
  /** @type {Map<string, Scan>} */
  let scans = new Map();
  const scan = (/** @type {string} */ text) => {
    let found = scans.get(text);
    if (!found) {
      found = { count: 0, labels: [] };
      let start = 0;
      for (const { label, begin, upTo } of labeled(text)) {
        found.count += count(text.slice(start, begin));
        const its = count(upTo);
        if (its) found.labels.push({ label, index: found.count + its - 1 });
        start = begin;
      }
      found.count += count(text.slice(start));
      scans.set(text, found);
    }
    return found;
  };

  /** @type {Piece[]} */
  let pieces = [];
  /** @type {Map<HTMLElement, Piece>} */
  const drawn = new Map();
  let waiting = false;
  /** Number what's shown, once, before the page is next painted */
  const soon = () => {
    if (waiting || !drawn.size) return; // (with nothing drawn yet, KaTeX may not be there to count with)
    waiting = true;
    requestAnimationFrame(() => {
      waiting = false;
      number();
    });
  };
  const number = () => {
    for (const element of drawn.keys()) if (!element.isConnected) drawn.delete(element);
    const shown = [...drawn].filter(([, { text }]) => scan(text).count)
      .map(([element, piece]) => ({ element, ...piece, top: element.getBoundingClientRect().top }))
      .sort((a, b) => a.top - b.top);
    const { numbers, elements } = numbering(pieces, shown, scan);
    elements.forEach(({ start, again }, k) => {
      const preview = shown[k].element.shadowRoot?.getElementById("preview");
      if (!preview) return;
      preview.style.counterReset = from(start);
      for (const name of [".eqn-num", ".mml-eqn-num"])
        preview.querySelectorAll(name).forEach((line, index) => {
          const had = again.get(index);
          if (had !== undefined) line.setAttribute("data-kilojoule-number", `(${had})`);
          else line.removeAttribute("data-kilojoule-number");
        });
    });
    for (const element of drawn.keys()) {
      const preview = element.shadowRoot?.getElementById("preview");
      if (!preview) continue;
      refer(preview, numbers);
      raise(preview);
    }
  };

  const render = markdown.renderOutputItem;
  markdown.renderOutputItem = (/** @type {any} */ item, /** @type {HTMLElement} */ element, /** @type {any[]} */ ...rest) => {
    const done = render.call(markdown, item, element, ...rest);
    drawn.set(element, { id: item.id, text: item.text() });
    soon();
    return done;
  };

  context.onDidReceiveMessage?.((/** @type {{ pieces: Piece[] }} */ message) => {
    pieces = message.pieces;
    const kept = new Set([...pieces, ...drawn.values()].map((p) => p.text));
    scans = new Map([...scans].filter(([text]) => kept.has(text)));
    soon();
  });
  context.postMessage?.({ type: "ready" });
}
