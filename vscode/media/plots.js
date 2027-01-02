// @ts-check
// The Plots page: a fluid's property diagrams, a property against
// temperature, and the snippets that plot. One that's drawn from what's typed
// is drawn here first, then written into the notebook (page.js has what it
// shares with the others)
(function () {
  "use strict";
  let item; // the one in view
  let asked = 0; // the last drawing asked for: an older answer is dropped

  // @ts-ignore
  const page = window.kjPage({ values: {}, example: false }, {
    items: "plots",
    count: (n) => `${n} plots`,
    group: (p) => p.category,
    row: (p) => [el("span", { class: "name" }, p.name)],

    shown(p) {
      item = p;
      $("withExample").hidden = !p.example;
      $("drawing").hidden = !p.draws;
      $("picture").replaceChildren();
      asked++; // a drawing on its way is of the last one
      drawFields(p);
      return [drawn(p.head),
        p.picture && el("figure", {}, el("img", { src: p.picture, alt: `What ${p.name} gives` })),
        p.output && drawn(p.output, { class: "output" }),
        p.code && drawn(p.code), p.tail && drawn(p.tail)];
    },

    call: (p) => ({ id: p.id, values: values(p), example: p.example && !!state.example }),

    answered(data) {
      if (data.what !== "draw" || data.asked !== asked) return;
      const { picture, message } = data.result ?? { picture: "", message: data.error };
      $("picture").replaceChildren(
        ...(picture ? [el("figure", {}, el("img", { src: picture, alt: `${item.name}, drawn from what's typed above` }))] : []),
        ...(message ? [el("p", { class: picture ? "hint" : "error" }, message)] : []));
    },
  });
  const { state, $, el, drawn, save } = page;

  /** What's typed for a plot: kept for each, so going to another and back loses nothing */
  const values = (p) => Object.fromEntries(p.fields.map((f) => [f.name, state.values[p.id]?.[f.name] ?? f.value]));

  function drawFields(p) {
    const now = values(p);
    const keep = (name) => (e) => {
      state.values[p.id] = { ...values(p), [name]: e.target.value.trim() };
      save();
    };
    $("options").replaceChildren(...p.fields.map((f) => el("label", { class: "choice", title: f.hint }, el("span", {}, f.label),
      f.choices.length
        ? el("select", { "data-field": f.name, onchange: keep(f.name) }, ...f.choices.map((c) => el("option", { value: c, selected: c === now[f.name] }, c)))
        : el("input", { type: "text", "data-field": f.name, value: now[f.name], autocomplete: "off", spellcheck: "false", oninput: keep(f.name),
          onkeydown: (e) => {
            if (e.key !== "Enter" || e.isComposing) return;
            e.preventDefault();
            draw();
          } }))));
  }

  function draw() {
    if (!item?.draws) return;
    $("picture").replaceChildren(el("p", { class: "hint" }, "Drawing it…"));
    page.ask("draw", ++asked, { id: item.id, values: values(item) });
  }

  $("draw").addEventListener("click", draw);
  page.keep("example");
  page.ready();
})();
