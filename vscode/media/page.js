// @ts-check
// What the pages share: the search box, the list, the one picked, and
// talking to the extension. Everything they show comes from kiloJoule
// through it. The page is in a host: VS Code's webview, or another that
// sets window.kjHost while the page's script runs (JupyterLab's extension):
//   host.find(id)        the page's element with that id
//   host.post(message)   to the extension
//   host.listen(f)       f(message) for each one from the extension
//   host.getState(), host.setState(state)   what the page remembers
//   host.draw(element, text)   draw what kiloJoule wrote into an element (optional;
//                        without it the text is HTML the extension drew)
//   host.width()         the page's width
// Each page's own script calls kjPage(start, own):
//   start         what it remembers besides the words and the one picked
//   own.items     the name an answer gives its list
//   own.query     what a search asks, besides the words
//   own.found     an answer to a search, before the list is drawn (optional)
//   own.row       what a list row shows: the elements of an item
//   own.group     the heading an item is listed under (optional)
//   own.count     "24 formulas"
//   own.picking   another is being picked: forget what was chosen for the last (optional)
//   own.shown     the item picked, ready to draw: the elements of #about
//   own.call      what inserting or copying it sends, or nothing if it can't be
//   own.link      a link pressed in it: true if the page followed it (optional)
//   own.defaults  the settings the page starts with (optional)
//   own.cleared   Clear pressed: forget what else narrows the list (optional)
//   own.answered  the answer to something the page asked with ask() (optional)
/** @param {any} start @param {any} own */
// @ts-ignore
window.kjPage = function (start, own) {
  "use strict";
  // @ts-ignore
  const host = window.kjHost ?? vscodeHost();
  /** @returns {any} */
  const $ = (id) => host.find(id);
  /** A row's id: the pages of a host may share a document */
  const rowId = (i) => `${own.items}-result-${i}`;

  const state = { text: "", picked: "", ...start, ...(host.getState() || {}) };
  let found = [];
  let shown; // the item in view
  let asked = 0; // the last search, and the last item, asked for: older answers are dropped
  let askedFor = 0;
  let timer;

  const save = () => host.setState(state);
  const post = (message) => host.post(message);

  /** An element: el("li", {class: "x"}, child, …) */
  function el(tag, given = {}, ...children) {
    const made = document.createElement(tag);
    for (const [name, value] of Object.entries(given)) {
      if (name.startsWith("on")) made.addEventListener(name.slice(2), value);
      else if (value === true) made.setAttribute(name, "");
      else if (value !== false && value !== undefined) made.setAttribute(name, value);
    }
    made.append(...children);
    return made;
  }

  /** What kiloJoule wrote, drawn: in VS Code, HTML the extension drew from
   * its Markdown (the page's security policy lets no script in it run);
   * in another host, the Markdown, which the host draws */
  function drawn(text, given = {}) {
    const div = el("div", given);
    if (host.draw) host.draw(div, text);
    else div.innerHTML = text;
    return div;
  }

  /** A button that takes away something that narrows the list */
  const chip = (text, remove) => el("button", { class: "chip", title: "Take this away", onclick: () => {
    remove();
    find();
  } }, `${text}  ✕`);

  // ------------------------------------------------------------ searching

  function find() {
    clearTimeout(timer);
    save();
    post({ type: "find", asked: ++asked, state: { text: state.text, ...own.query?.() } });
  }

  function onFound(message) {
    if (message.asked !== asked) return;
    found = message[own.items];
    own.found?.(message);
    $("messages").replaceChildren(...message.messages.map((m) => el("p", { class: "error" }, m)));
    $("count").textContent = found.length === message.total ? own.count(message.total)
      : `${found.length} of ${own.count(message.total)}`;
    drawResults();
    if (!found.some((f) => f.id === state.picked)) pick(found[0]?.id ?? "");
    else if (shown?.id !== state.picked) pick(state.picked);
    save();
  }

  function drawResults() {
    let group;
    $("results").replaceChildren(...found.flatMap((f, i) => {
      const row = el("li", { role: "option", id: rowId(i), title: f.description || f.name,
        onclick: () => pick(f.id), ondblclick: () => insert("cell") }, ...own.row(f));
      const heading = own.group?.(f);
      if (heading === group) return [row];
      group = heading;
      return [el("li", { class: "group", role: "presentation" }, heading), row];
    }));
    markPicked();
  }

  function markPicked() {
    const index = found.findIndex((f) => f.id === state.picked);
    found.forEach((_, i) => $(rowId(i))?.setAttribute("aria-selected", String(i === index)));
    if (index < 0) {
      $("results").removeAttribute("aria-activedescendant");
      return;
    }
    $("results").setAttribute("aria-activedescendant", rowId(index));
    if (index) $(rowId(index))?.scrollIntoView({ block: "nearest" });
    else $("results").scrollTop = 0; // its heading too
  }

  // ------------------------------------------------------- the one picked

  function pick(id) {
    if (id !== state.picked) own.picking?.();
    state.picked = id;
    save();
    markPicked();
    if (!id) {
      shown = undefined;
      askedFor++;
      $("shown").hidden = true;
      return;
    }
    if (shown?.id !== id) post({ type: "show", asked: ++askedFor, id });
  }

  function onShown(message) {
    if (message.asked !== askedFor) return;
    shown = message.item;
    $("about").replaceChildren(...own.shown(shown).filter(Boolean));
    $("use").hidden = !own.call(shown);
    $("shown").hidden = false;
    $("shown").scrollTop = 0;
  }

  /** @param {"insert" | "copy"} type @param {object} more */
  function use(type, more) {
    // a double click's first click may still be fetching it
    const call = shown?.id === state.picked && own.call(shown);
    if (call) post({ type, ...more, ...call });
  }
  const insert = (where) => use("insert", { where });
  const copy = (button) => use("copy", { button });

  // ------------------------------------------------------------ messages

  function notice(text, buttons = []) {
    $("notice").replaceChildren(el("p", {}, text), ...buttons.map(([label, type]) => el("button", { onclick: () => post({ type }) }, label)));
    $("notice").hidden = false;
  }

  host.listen((data) => {
    switch (data.type) {
      case "defaults":
        own.defaults?.(data);
        break;
      case "starting":
        $("browser").hidden = true;
        notice("Starting kiloJoule…");
        break;
      case "context":
        $("browser").hidden = false;
        $("notice").hidden = true;
        if (data.messages.length) notice(data.messages.join("\n"));
        else if (data.needsSetup) notice("This notebook doesn't import kiloJoule yet.", [["Insert the setup cell", "setup"]]);
        shown = undefined; // another course has others, and another textbook other equation numbers
        find();
        break;
      case "problem":
        $("browser").hidden = true;
        notice(data.message, data.action === "python" ? [["Choose Python", "choosePython"], ["Try again", "retry"]] : [["Try again", "retry"]]);
        break;
      case "found":
        onFound(data);
        break;
      case "shown":
        onShown(data);
        break;
      case "copied": {
        const button = $(data.button);
        if (!button) break;
        button.dataset.label ??= button.textContent;
        button.textContent = "Copied";
        setTimeout(() => (button.textContent = button.dataset.label), 1500);
        break;
      }
      case "failed":
        $("messages").replaceChildren(el("p", { class: "error" }, data.message));
        break;
      case "answered":
        own.answered?.(data);
        break;
    }
  });

  // -------------------------------------------------------------- events

  $("words").value = state.text;
  $("words").addEventListener("input", () => {
    state.text = $("words").value;
    clearTimeout(timer);
    timer = setTimeout(find, 120);
  });
  /** An arrow key (or Home, End in the list) picks another */
  function step(e) {
    const index = found.findIndex((f) => f.id === state.picked);
    const to = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: found.length - 1 }[e.key];
    if (to === undefined || (e.target === $("words") && (e.key === "Home" || e.key === "End"))) return false;
    e.preventDefault();
    if (found[to]) pick(found[to].id);
    return true;
  }
  for (const id of ["words", "results"])
    $(id).addEventListener("keydown", (e) => {
      if (!step(e) && e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        insert(e.ctrlKey || e.metaKey ? "cursor" : "cell");
      }
    });
  $("clear").addEventListener("click", () => {
    state.text = $("words").value = "";
    own.cleared?.();
    $("words").focus();
    find();
  });
  $("insert").addEventListener("click", () => insert("cell"));
  $("cursor").addEventListener("click", () => insert("cursor"));
  $("copy").addEventListener("click", () => copy("copy"));
  $("about").addEventListener("click", (e) => {
    const link = e.target.closest?.("a[href]");
    if (!link) return;
    e.preventDefault();
    e.stopPropagation();
    const href = link.getAttribute("href");
    // docs: the item's own page in the docs, which a host may open beside the notebook
    if (!own.link?.(href, shown)) post({ type: "open", href, docs: !!shown?.docs && href === shown.docs });
  });

  /** A checkbox whose setting the page keeps */
  function keep(name) {
    $(name).checked = !!state[name];
    $(name).addEventListener("change", () => {
      state[name] = $(name).checked;
      save();
    });
  }

  /** Ask the extension something of the page's own; the answer comes to own.answered, with `asked` and `what` as sent */
  const ask = (what, asked, more) => post({ type: "ask", what, asked, ...more });

  return { state, $, el, drawn, chip, save, find, pick, copy, keep, ask, width: () => host.width(), ready: () => post({ type: "ready" }) };

  /** VS Code's webview: the page is the document */
  function vscodeHost() {
    // @ts-ignore
    const vscode = acquireVsCodeApi();
    return {
      find: (id) => document.getElementById(id),
      post: (message) => vscode.postMessage(message),
      listen: (f) => window.addEventListener("message", ({ data }) => f(data)),
      getState: () => vscode.getState(),
      setState: (kept) => vscode.setState(kept),
      width: () => window.innerWidth,
    };
  }
};
