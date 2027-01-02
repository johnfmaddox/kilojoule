// @ts-check
// Runs in the notebook's own page, beside VS Code's Markdown renderer. The
// tables kiloJoule shows are HTML, and their headings have symbols as math
// ($T$). JupyterLab sets math wherever it is, but VS Code leaves HTML as it's
// written. This sets the math in a table's headings, cells and caption, with
// the KaTeX that VS Code's own Markdown renderer has. tables-html.js does the
// same for an output that is HTML and not Markdown.

/** Math in a text: $T$, but not a price ($5 to $6) or an escaped \$ */
const MATH = /(?<![\\$])\$(?![\s$])((?:\\.|[^\\$])+?)(?<!\s)\$(?![\d$])/g;

/** A text as what's outside its math and what's in it, by turns
 * @param {string} text @returns {string[]} */
export const parts = (text) => text.split(MATH);

/** The texts with math in what's been drawn: in its tables, and not in code
 * @param {ParentNode & Node} root @returns {Text[]} */
function mathIn(root) {
  if (!root.querySelector("th, td, caption")) return [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  /** @type {Text[]} */
  const texts = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const parent = node.parentElement;
    if (parts(node.nodeValue ?? "").length > 1 && parent?.closest("th, td, caption") && !parent.closest("code, pre, script, style, .katex"))
      texts.push(/** @type {Text} */ (node));
  }
  return texts;
}

/** Set a text's math. What KaTeX can't set stays as it's written
 * @param {Text} text @param {any} md the Markdown renderer's parser, with its math */
function set(text, md) {
  text.replaceWith(...parts(text.data).map((part, i) => {
    if (i % 2 === 0) return part;
    const math = `$${part}$`;
    // others' additions to the renderer look at the output that's drawn (VS Code's own, for a Mermaid diagram)
    const outputItem = { id: "", mime: "text/markdown", metadata: {}, text: () => math };
    const html = md.renderInline(math, { outputItem });
    if (!html.includes('class="katex"') || html.includes("katex-error")) return math;
    const span = document.createElement("span");
    span.innerHTML = html;
    return span;
  }));
}

/** Have a renderer's tables get their math once they're drawn. Whatever goes
 * wrong with the math, the table is shown
 * @param {any} renderer one of VS Code's @param {() => Promise<any>} markdown gives its Markdown renderer */
export function extend(renderer, markdown) {
  /** @type {any} */
  let md;
  const draw = renderer.renderOutputItem;
  renderer.renderOutputItem = async (/** @type {any} */ item, /** @type {HTMLElement} */ element, /** @type {any[]} */ ...rest) => {
    const done = await draw.call(renderer, item, element, ...rest);
    try {
      const texts = mathIn(element.shadowRoot ?? element);
      if (texts.length && !md) (await markdown()).extendMarkdownIt((/** @type {any} */ it) => (md = it));
      for (const text of texts) set(text, md);
    } catch (error) {
      console.warn("kiloJoule: the math in a table isn't set.", error);
    }
    return done;
  };
}

/** @param {any} context VS Code's, for a notebook renderer */
export async function activate(context) {
  const markdown = await context.getRenderer("vscode.markdown-it-renderer");
  if (markdown) extend(markdown, async () => markdown);
}
