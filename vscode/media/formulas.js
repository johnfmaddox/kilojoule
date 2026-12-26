// @ts-check
// The Formulas page (page.js has what it shares with the others)
(function () {
  "use strict";
  let ranges = [];

  // @ts-ignore
  const page = window.kjPage({ applies_to: {}, given: [], options: {}, comments: undefined, showcalc: undefined, narrow: undefined }, {
    items: "formulas",
    count: (n) => `${n} formulas`,
    query: () => ({ applies_to: state.applies_to, given: state.given }),
    row: (f) => [el("span", { class: "name" }, f.name), el("span", { class: "source" }, f.source || f.kind)],

    found(message) {
      ranges = message.ranges;
      // a choice or value that couldn't be used is taken back, and a message says why
      const kept = new Set(message.given.map((g) => g.name));
      state.given = state.given.filter((g) => kept.has(g.name));
      state.applies_to = Object.fromEntries(message.choices.filter((c) => c.chosen).map((c) => [c.key, c.chosen]));
      drawChoices(message.choices);
      drawRanges();
      // what narrows the list, seen with the drop-downs closed too
      $("given").replaceChildren(
        ...Object.entries(state.applies_to).map(([key, value]) => chip(value, () => delete state.applies_to[key])),
        ...message.given.map((g) => chip(g.text, () => (state.given = state.given.filter((x) => x.name !== g.name)))));
    },

    picking: () => (state.options = {}),

    shown(f) {
      drawOptions(f);
      return [drawn(f.head),
        ...f.figures.map((g) => el("figure", {}, el("img", { src: g.src, alt: g.alt }), drawn(g.caption))),
        drawn(f.tail),
        f.computes && el("button", { id: "python", class: "secondary", title: "Copy it as Python that runs without kiloJoule",
          onclick: () => page.copy("python") }, "Copy as plain Python")];
    },

    call(f) {
      if (!f.computes) return undefined;
      const target = $("target")?.value;
      return { showcalc: state.showcalc, call: { id: f.id, target: target && target !== f.output ? target : null,
        options: { ...state.options }, comments: state.comments } };
    },

    link(href, f) {
      const id = f?.links[href];
      if (id) page.pick(id); // a related formula opens here, whether the search found it or not
      return !!id;
    },

    defaults(data) {
      state.comments ??= data.comments;
      state.showcalc ??= data.showcalc;
      $("comments").checked = state.comments;
      $("showcalc").checked = state.showcalc;
    },

    cleared: () => Object.assign(state, { applies_to: {}, given: [] }),
  });
  const { state, $, el, drawn, chip, find, save } = page;

  function drawChoices(choices) {
    const had = document.activeElement?.id;
    $("choices").replaceChildren(...choices.map((c) => {
      const select = el("select", { id: `choice-${c.key}`, onchange: (e) => {
        if (e.target.value) state.applies_to[c.key] = e.target.value;
        else delete state.applies_to[c.key];
        find();
      } }, el("option", { value: "" }, `any (${c.any})`),
      ...c.values.map(([v, n]) => el("option", { value: v, selected: v === c.chosen }, `${v} (${n})`)));
      return el("label", { class: c.chosen ? "choice chosen" : "choice" }, el("span", {}, c.key.replaceAll("_", " ")), select);
    }));
    if (had?.startsWith("choice-")) $(had)?.focus();
  }

  function drawRanges() {
    const keep = $("symbol").value;
    $("symbol").replaceChildren(...ranges.map((r) => el("option", { value: r.name }, r.name)));
    if (ranges.some((r) => r.name === keep)) $("symbol").value = keep;
    else fillUnits();
    $("value").hidden = !ranges.length;
  }

  function fillUnits() {
    $("units").value = ranges.find((r) => r.name === $("symbol").value)?.units ?? "";
  }

  function drawOptions(f) {
    const made = !f.computes ? [] : f.options.map((o) =>
      el("label", { class: "choice" }, el("span", {}, o.name.replaceAll("_", " ")),
        el("select", { onchange: (e) => {
          if (e.target.value) state.options[o.name] = e.target.value;
          else delete state.options[o.name];
          save();
        } }, el("option", { value: "" }, "choose in the cell"),
        ...o.choices.map((c) => el("option", { value: c, selected: state.options[o.name] === c }, c)))));
    if (f.targets.length > 1)
      made.unshift(el("label", { class: "choice" }, el("span", {}, "find"),
        el("select", { id: "target", title: "The symbol the call finds" },
          ...f.targets.map((t) => el("option", { value: t, selected: t === (f.output ?? f.targets[0]) }, t)))));
    $("options").replaceChildren(...made);
  }

  $("symbol").addEventListener("change", fillUnits);
  $("value").addEventListener("submit", (e) => {
    e.preventDefault();
    const name = $("symbol").value;
    const value = $("amount").value.trim();
    if (!name || !value) return;
    state.given = [...state.given.filter((g) => g.name !== name), { name, value, units: $("units").value.trim() }];
    $("amount").value = "";
    find();
  });
  $("narrow").open = state.narrow ?? window.innerWidth >= 720; // a side bar has little room
  $("narrow").addEventListener("toggle", () => {
    state.narrow = $("narrow").open;
    save();
  });
  page.keep("comments");
  page.keep("showcalc");
  page.ready();
})();
