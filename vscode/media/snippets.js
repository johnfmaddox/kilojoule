// @ts-check
// The Snippets page (page.js has what it shares with the others)
(function () {
  "use strict";
  // @ts-ignore
  const page = window.kjPage({ example: false }, {
    items: "snippets",
    count: (n) => `${n} snippets`,
    group: (s) => s.category,
    row: (s) => [el("span", { class: "name" }, s.name, ...(s.own ? [el("span", { class: "source" }, "your own")] : []))],

    shown(s) {
      $("withExample").hidden = !s.example;
      return [drawn(s.head),
        s.picture && el("figure", {}, el("img", { src: s.picture, alt: `What ${s.name} gives` })),
        s.output && drawn(s.output, { class: "output" }),
        drawn(s.code), s.tail && drawn(s.tail)];
    },

    call: (s) => ({ id: s.id, example: s.example && !!state.example }),
  });
  const { state, $, el, drawn } = page;

  page.keep("example");
  page.ready();
})();
