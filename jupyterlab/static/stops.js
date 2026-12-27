// Tab stops in a cell of JupyterLab: a snippet as VS Code writes it
// (kilojoule/snippets/_syntax.py), put in the cell's editor with its stops
// to go through. Tab and Shift+Tab go from one to the next, a stop written
// twice is typed in both places at once, and a stop with a list shows it,
// to pick from with the arrow keys. Typing or clicking anywhere else ends it.
//
// parse() reads the snippet. machinery() is the part in the editor, made of
// the two CodeMirror modules JupyterLab shares.
(function (root, made) {
  if (typeof module === "object" && module.exports) module.exports = made;
  else root.kjStops = made;
})(typeof self === "undefined" ? this : self, (() => {
  "use strict";

  // the same four forms, in the same order, as _syntax.py's _STOP
  const STOP = /\\([\\$},|])|\$\{(\d+)\|((?:\\.|[^|\\])*)\|\}|\$\{(\d+)(?::((?:\\.|[^}\\])*))?\}|\$(\d+)/gs;
  const plain = (text) => text.replace(/\\(.)/gs, "$1");

  /**
   * A snippet's text, and where its stops are in it
   * @param {string} snippet
   * @param {string} [indent] what its lines after the first start with: the cursor's line's own
   * @returns {{text: string, ranges: {number: number, from: number, to: number}[], order: number[],
   *            choices: Record<number, string[]>}} order: the stops' numbers as Tab reaches them,
   *            0 last (the end of the text, if the snippet names none)
   */
  function parse(snippet, indent = "") {
    if (indent) snippet = snippet.replaceAll("\n", "\n" + indent);
    /** @type {(string | {number: number})[]} */
    const pieces = [];
    /** @type {Record<number, string>} */
    const values = {};
    /** @type {Record<number, string[]>} */
    const choices = {};
    let last = 0;
    for (const m of snippet.matchAll(STOP)) {
      pieces.push(snippet.slice(last, m.index));
      last = m.index + m[0].length;
      if (m[1] !== undefined) {
        pieces.push(m[1]);
        continue;
      }
      const number = Number(m[2] ?? m[4] ?? m[6]);
      let value = m[5];
      if (m[2] !== undefined) {
        const items = (m[3].match(/(?:\\.|[^,\\])+|(?<=^|,)(?=,|$)/gs) ?? [""]).map(plain);
        choices[number] ??= items;
        value = m[3].match(/^(?:\\.|[^,\\])*/s)[0];
      }
      // the first one that says what it's filled in with says it for them all
      values[number] = values[number] || (value === undefined ? "" : plain(value));
      pieces.push({ number });
    }
    pieces.push(snippet.slice(last));
    let text = "";
    const ranges = [];
    for (const piece of pieces) {
      if (typeof piece === "string") text += piece;
      else {
        ranges.push({ number: piece.number, from: text.length, to: text.length + values[piece.number].length });
        text += values[piece.number];
      }
    }
    if (!(0 in values)) ranges.push({ number: 0, from: text.length, to: text.length });
    const numbers = [...new Set(ranges.map((r) => r.number))].sort((a, b) => a - b);
    return { text, ranges, order: [...numbers.filter((n) => n), 0], choices };
  }

  /**
   * The stops in an editor
   * @param {any} state the module @codemirror/state @param {any} view the module @codemirror/view
   */
  function machinery({ StateField, StateEffect, EditorSelection, Prec }, { Decoration, EditorView, showTooltip }) {
    const put = StateEffect.define(); // the stops from here on, or null: none

    /** A snippet's stops in a document, and the one the cursor is at */
    class Stops {
      /**
       * @param {{number: number, from: number, to: number}[]} ranges @param {number[]} order
       * @param {Record<number, string[]>} choices @param {number} at the place in `order`
       */
      constructor(ranges, order, choices, at) {
        this.ranges = ranges;
        this.order = order;
        this.choices = choices;
        this.at = at;
        this.number = order[at];
        this.here = ranges.filter((r) => r.number === this.number);
        /** the list to pick from here, if this stop has one @type {string[] | undefined} */
        this.list = choices[this.number];
      }

      to(at) {
        return new Stops(this.ranges, this.order, this.choices, at);
      }

      /** After changes: what's typed at the edge of this stop is in it, and in no other */
      map(changes) {
        const ranges = this.ranges.map((r) => {
          const mine = r.number === this.number;
          const from = changes.mapPos(r.from, mine ? -1 : 1);
          return { number: r.number, from, to: Math.max(from, changes.mapPos(r.to, mine ? 1 : -1)) };
        });
        return new Stops(ranges, this.order, this.choices, this.at);
      }

      /** This stop, selected: each place it's written */
      get selection() {
        return EditorSelection.create(this.here.map((r) => EditorSelection.range(r.from, r.to)));
      }

      holds(selection) {
        return selection.ranges.every((s) => this.here.some((r) => r.from <= s.from && s.to <= r.to));
      }
    }

    const mark = Decoration.mark({ class: "kj-stop" });

    const field = StateField.define({
      create: () => null,
      update(stops, tr) {
        for (const effect of tr.effects) if (effect.is(put)) return effect.value;
        if (stops && tr.docChanged) stops = stops.map(tr.changes);
        // the cursor put anywhere else is the end of it
        if (stops && tr.selection && !stops.holds(tr.selection)) stops = null;
        return stops;
      },
      provide: (f) => [
        EditorView.decorations.from(f, (stops) => stops
          ? Decoration.set(stops.ranges.filter((r) => r.to > r.from).map((r) => mark.range(r.from, r.to)), true)
          : Decoration.none),
        // for key bindings of JupyterLab's, which are chosen by what the editor is
        EditorView.editorAttributes.from(f, (stops) => (stops ? { class: "kj-stops" } : null)),
        showTooltip.from(f, (stops) => (stops?.list ? { pos: stops.here[0].from, above: false, create: list } : null)),
      ],
    });

    /** @returns {Stops | null} */
    const stopsOf = (view) => view.state.field(field, false) ?? null;

    /** The list of a stop's choices, under it */
    function list(view) {
      const dom = document.createElement("ul");
      dom.className = "kj-choices";
      dom.setAttribute("role", "listbox");
      dom.setAttribute("aria-label", "Choices: the arrow keys change it, Tab goes on");
      // a click in the list leaves the cursor in the cell
      dom.addEventListener("mousedown", (event) => {
        event.preventDefault();
        const item = /** @type {HTMLElement} */ (event.target).closest("li");
        if (item && choose(view, [...dom.children].indexOf(item))) next(view);
      });
      const draw = (state) => {
        const stops = state.field(field, false);
        if (!stops?.list) return;
        const now = state.sliceDoc(stops.here[0].from, stops.here[0].to);
        dom.replaceChildren(...stops.list.map((choice) => {
          const item = document.createElement("li");
          item.textContent = choice;
          item.setAttribute("role", "option");
          item.setAttribute("aria-selected", String(choice === now));
          return item;
        }));
        dom.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
      };
      draw(view.state);
      return { dom, update: (update) => draw(update.state) };
    }

    /** Write a choice of this stop's list in its place: the one numbered `index` */
    function choose(view, index) {
      const stops = stopsOf(view);
      if (!stops?.list?.[index] && stops?.list?.[index] !== "") return false;
      const changes = view.state.changes(stops.here.map((r) => ({ from: r.from, to: r.to, insert: stops.list[index] })));
      const then = stops.map(changes);
      view.dispatch({ changes, selection: then.selection, effects: put.of(then), scrollIntoView: true, userEvent: "input.complete" });
      return true;
    }

    /** The choice after this one in the list (`by` 1) or before it (-1); false where there's no list */
    function turn(view, by) {
      const stops = stopsOf(view);
      if (!stops?.list) return false;
      const now = stops.list.indexOf(view.state.sliceDoc(stops.here[0].from, stops.here[0].to));
      const count = stops.list.length;
      return choose(view, now < 0 ? (by > 0 ? 0 : count - 1) : (now + by + count) % count);
    }

    /** Go to the stop `by` places on; at stop 0, the last, it's over. False if there are no stops here */
    function move(view, by) {
      const stops = stopsOf(view);
      if (!stops) return false;
      const at = stops.at + by;
      if (at < 0) return true;
      const then = stops.to(at);
      const over = then.number === 0;
      view.dispatch({ selection: then.selection, effects: put.of(over ? null : then), scrollIntoView: true });
      return true;
    }

    const next = (view) => move(view, 1);
    const previous = (view) => move(view, -1);

    /** Leave the stops as text; false if there are none */
    function end(view) {
      if (!stopsOf(view)) return false;
      view.dispatch({ effects: put.of(null) });
      return true;
    }

    // The keys, ahead of the editor's own and of JupyterLab's, which is given the keys an editor leaves:
    // Tab indents or completes, Shift+Tab shows help, Escape leaves the cell, and an arrow key on a cell's
    // first line goes to the cell above. A list of completions that's open has the keys before this.
    const keys = Prec.highest(EditorView.domEventHandlers({
      keydown(event, view) {
        const stops = stopsOf(view);
        if (!stops || event.isComposing || event.ctrlKey || event.altKey || event.metaKey) return false;
        if (event.key === "Tab") return event.shiftKey ? previous(view) : next(view);
        if (event.shiftKey) return false;
        if (event.key === "Escape") return end(view);
        if (!stops.list) return false;
        if (event.key === "ArrowDown") return turn(view, 1);
        if (event.key === "ArrowUp") return turn(view, -1);
        if (event.key === "Enter") return next(view);
        return false;
      },
    }));

    const extension = [field, keys];

    /**
     * Put a snippet in an editor, at its first stop
     * @param {any} view the editor's EditorView, with `extension` in it
     * @param {string} snippet
     * @param {{from: number, to: number}} [range] what it replaces: the selection, if not given
     */
    function insert(view, snippet, range) {
      const state = view.state;
      const { from, to } = range ?? state.selection.main;
      const line = state.doc.lineAt(from);
      const { text, ranges, order, choices } = parse(snippet, /^[ \t]*/.exec(line.text.slice(0, from - line.from))[0]);
      const stops = new Stops(ranges.map((r) => ({ number: r.number, from: r.from + from, to: r.to + from })), order, choices, 0);
      view.dispatch({
        changes: { from, to, insert: text },
        selection: stops.selection,
        effects: put.of(stops.number === 0 ? null : stops),
        scrollIntoView: true,
        userEvent: "input.complete",
      });
    }

    /** The editor an element of a page is in, or is */
    const viewOf = (dom) => EditorView.findFromDOM(dom);

    return { extension, field, insert, next, previous, end, stopsOf, viewOf };
  }

  return { parse, machinery };
})());
