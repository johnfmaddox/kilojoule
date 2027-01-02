// @ts-check
// The Figures page (page.js has what it shares with the others)
(function () {
  "use strict";
  // @ts-ignore
  const page = window.kjPage({}, {
    items: "figures",
    count: (n) => `${n} parts`,
    group: (p) => p.category,
    row: (p) => [el("img", { src: p.picture, alt: "" }), el("span", { class: "name" }, p.name)],

    shown: (p) => {
      $("cursor").textContent = p.whole ? "At cursor" : "Part at cursor";
      $("copy").textContent = p.whole ? "Copy" : "Copy part";
      delete $("copy").dataset.label;
      return [drawn(p.head), el("figure", {}, el("img", { src: p.picture, alt: p.name })), drawn(p.code)];
    },

    call: (p) => ({ id: p.id }),
  });
  const { $, el, drawn } = page;

  $("results").classList.add("pictures");
  page.ready();
})();
