// @ts-check
// The pages' HTML, the same in every host: VS Code's extension takes it with
// require(), JupyterLab's from window.kjSkeleton. A page's own script
// (formulas.js, snippets.js, figures.js, properties.js, plots.js) fills it in; page.js has what they share.
(function (root, make) {
  // @ts-ignore
  if (typeof module === "object" && module.exports) module.exports = make();
  // @ts-ignore
  else root.kjSkeleton = make();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Each page: its script's name, its title, and the HTML of its own under
   * the search box (search) and beside the buttons (use) */
  const PAGES = {
    formulas: {
      id: "formulas",
      title: "Formulas",
      placeholder: "Nusselt cylinder, view factor, fin…",
      search: `<details id="narrow">
      <summary>Narrow the list</summary>
      <div id="choices"></div>
      <form id="value" class="line" title="Keep the formulas whose range admits a value">
        <select id="symbol" aria-label="Symbol"></select>
        <input id="amount" type="text" placeholder="2e4" aria-label="Value" autocomplete="off">
        <input id="units" type="text" placeholder="units" aria-label="Units" autocomplete="off" spellcheck="false">
        <button type="submit" class="secondary">Add</button>
      </form>
    </details>
    <div id="given"></div>`,
      use: `<div class="line checks">
        <label title="An argument on each line, with what it is and its units"><input id="comments" type="checkbox"> Comments</label>
        <label title="Start a new cell with %%kilojoule, so running it shows the calculation"><input id="magic" type="checkbox"> <code>%%kilojoule</code></label>
      </div>`,
    },
    snippets: {
      id: "snippets",
      title: "Snippets",
      placeholder: "plot, table, solve…",
      search: "",
      use: `<div class="line checks">
        <label id="withExample" title="Put a cell that defines the example's values first, so it runs as it is"><input id="example" type="checkbox"> With example data</label>
      </div>`,
    },
    properties: {
      id: "properties",
      title: "Properties",
      placeholder: "water, R134a, copper, black paint…",
      search: `<label class="choice wide"><span>kind</span><select id="kind" aria-label="Kind of substance"></select></label>`,
      use: `<div class="line checks">
        <label class="pick">insert <select id="what" title="What the buttons above insert or copy">
          <option value="load">the line that loads its properties</option>
          <option value="lookup">a property at the state below</option>
        </select></label>
        <label class="pick" id="finding" hidden>find <select id="find" title="The property the inserted line looks up"></select></label>
        <label id="withMagic" hidden title="Start a new cell with %%kilojoule, so running it shows the calculation"><input id="magic" type="checkbox"> <code>%%kilojoule</code></label>
      </div>
      <form id="state" aria-label="A state to look up">
        <div id="rows"></div>
        <div class="line"><button type="submit" class="secondary" title="Look up its properties at this state, here">Look up</button></div>
      </form>
      <div id="values" role="status" aria-live="polite"></div>`,
    },
    plots: {
      id: "plots",
      title: "Plots",
      placeholder: "T-s diagram, conductivity, line plot…",
      search: "",
      use: `<div class="line checks">
        <label id="withExample" hidden title="Put a cell that defines the example's values first, so it runs as it is"><input id="example" type="checkbox"> With example data</label>
      </div>
      <div id="drawing" hidden>
        <div class="line"><button id="draw" type="button" class="secondary" title="Draw it here from what's typed above, as the notebook would">Draw</button></div>
        <div id="picture" role="status" aria-live="polite"></div>
      </div>`,
    },
    figures: {
      id: "figures",
      title: "Figures",
      placeholder: "tube, arrow, turbine…",
      search: "",
      use: `<p class="hint"><b>Insert cell</b> makes a figure like the one below. The part alone goes in a figure you've started.</p>`,
    },
  };

  /** What a page's <body>, or the element that stands for it, holds
   * @param {{title: string, placeholder: string, search: string, use: string}} page */
  function body({ title, placeholder, search, use }) {
    return `<div id="notice" role="status" hidden></div>
<main id="browser" hidden>
  <section id="search" aria-label="Search">
    <div class="line">
      <input id="words" type="search" placeholder="${placeholder}" aria-label="Words to search for" autocomplete="off" spellcheck="false">
      <button id="clear" class="quiet" title="Back to every one">Clear</button>
    </div>
    ${search}
    <div id="messages" role="status"></div>
    <div id="count" aria-live="polite"></div>
  </section>
  <ul id="results" role="listbox" tabindex="0" aria-label="${title}"></ul>
  <article id="shown" aria-label="The one picked" hidden>
    <div id="use">
      <div id="options"></div>
      <div class="line buttons">
        <button id="insert" title="A new cell below the one selected; Tab goes from one part to the next">Insert cell</button>
        <button id="cursor" class="secondary" title="At the cursor, in the cell or Python file being edited">At cursor</button>
        <button id="copy" class="secondary" title="Copy the code">Copy</button>
      </div>
      ${use}
    </div>
    <div id="about"></div>
  </article>
</main>`;
  }

  return { PAGES, body };
});
