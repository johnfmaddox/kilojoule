// @ts-check
// The Properties page: the substances and materials kiloJoule has properties
// for, a state of the one picked looked up here, and the code that does the
// same in the notebook (page.js has what it shares with the others). The
// compressible flow calculators are in the list too: the same form, with
// words of their own (an item's labels) and values to start from.
(function () {
  "use strict";
  let item; // the one in view
  let asked = 0; // the last state asked for: an older answer is dropped

  // @ts-ignore
  const page = window.kjPage({ kind: "", models: {}, rows: {}, fixed: {}, what: "load", find: {}, magic: undefined }, {
    items: "properties",
    count: (n) => `${n} substances and materials`,
    query: () => ({ kind: state.kind }),
    group: (p) => p.kind,
    row: (p) => [el("span", { class: "name" }, p.name), el("span", { class: "source" }, p.detail)],

    found(message) {
      const total = message.kinds.reduce((sum, k) => sum + k.count, 0);
      $("kind").replaceChildren(el("option", { value: "" }, `any (${total})`),
        ...message.kinds.map((k) => el("option", { value: k.id, selected: k.id === state.kind }, `${k.name} (${k.count})`)));
    },

    shown(p) {
      item = p;
      const says = { ...WORDS, ...(p.labels ?? {}) };
      $("what").options[0].textContent = says.load;
      $("what").options[1].textContent = says.lookup;
      $("state").querySelector("button").textContent = says.button;
      $("options").replaceChildren(...(p.models.length < 2 ? [] : [el("label", { class: "choice" }, el("span", {}, "as"),
        el("select", { id: "model", title: "Which properties: the fluid's own, or the gas as an ideal gas", onchange: (e) => {
          state.models[p.id] = e.target.value;
          save();
          drawForm();
        } }, ...p.models.map((m) => el("option", { value: m.id, selected: m.id === model() }, m.name))))]));
      drawForm();
      return [drawn(p.head), drawn(p.tail)];
    },

    call: (p) => ({ id: p.id, model: model(), what: state.what, given: given(), find: $("find").value, magic: !!state.magic }),

    defaults(data) {
      state.magic ??= data.magic ?? true;
      $("magic").checked = state.magic;
    },

    cleared: () => (state.kind = ""),

    answered(data) {
      if (data.what !== "state" || data.asked !== asked) return;
      drawValues(data.result ?? { rows: [], source: "", message: data.error });
    },
  });
  const { state, $, el, drawn, find, save } = page;

  /** What the form says of a substance; a calculator has its own (its labels) */
  const WORDS = { load: "the line that loads its properties", lookup: "a property at the state below", button: "Look up", busy: "Looking it up…" };

  /** A property's full name, which can break after an underscore where there's little room */
  const long = (name) => name.split(/(?<=_)/).flatMap((part, i) => (i ? [el("wbr"), part] : [part]));

  /** The model whose properties are shown: the one chosen for this substance, or its first */
  const model = () => (item.models.some((m) => m.id === state.models[item.id]) ? state.models[item.id] : item.models[0].id);
  const form = () => item.forms[model()];

  /** The state's rows as typed: kept for each model, so the next substance starts at the same state */
  function rows() {
    const { count, given, start } = form();
    const kept = state.rows[model()] ?? [];
    return Array.from({ length: count }, (_, i) => {
      const name = given.some((g) => g.name === kept[i]?.name) ? kept[i].name : start[i];
      // (a calculator's form starts with values, so it shows something at once)
      return { name, value: kept[i]?.name === name ? kept[i].value ?? "" : form().values?.[name] ?? "", units: kept[i]?.name === name ? kept[i].units : unitsOf(name) };
    });
  }
  const unitsOf = (name) => form().given.find((g) => g.name === name)?.units ?? "";

  /** What the state takes besides, always there: humid air's pressure, which starts at 1 atm */
  function fixed() {
    const kept = state.fixed[model()] ?? {};
    return (form().fixed ?? []).map((f) => ({ name: f.name, words: f.words, value: kept[f.name]?.value ?? f.value, units: kept[f.name]?.units ?? f.units }));
  }
  function keepFixed(name, change) {
    const now = Object.fromEntries(fixed().map(({ name: n, value, units }) => [n, { value, units }]));
    change(now[name]);
    state.fixed[model()] = now;
    save();
  }
  /** The whole state as typed */
  const given = () => [...fixed().map(({ name, value, units }) => ({ name, value, units })), ...rows()];

  function keepRows(change) {
    const now = rows();
    change(now);
    state.rows[model()] = now;
    save();
  }

  function drawForm() {
    const { given, finds } = form();
    $("rows").replaceChildren(...fixed().map((row) => el("div", { class: "line" },
      el("select", { "aria-label": "Property", title: row.words, disabled: true }, el("option", {}, row.name)),
      el("input", { type: "text", value: row.value, placeholder: "value", "aria-label": `${row.name}: value`, autocomplete: "off", inputmode: "decimal",
        oninput: (e) => keepFixed(row.name, (now) => (now.value = e.target.value.trim())) }),
      el("input", { type: "text", value: row.units, placeholder: "units", "aria-label": `${row.name}: units`, autocomplete: "off", spellcheck: "false",
        oninput: (e) => keepFixed(row.name, (now) => (now.units = e.target.value.trim())) }))),
    ...rows().map((row, i) => el("div", { class: "line" },
      el("select", { "aria-label": "Property", title: given.find((g) => g.name === row.name)?.words, onchange: (e) => {
        keepRows((now) => (now[i] = { name: e.target.value, value: "", units: unitsOf(e.target.value) }));
        drawForm();
      } }, ...given.map((g) => el("option", { value: g.name, selected: g.name === row.name, title: g.words }, g.name))),
      el("input", { type: "text", value: row.value, placeholder: "value", "aria-label": `${row.name}: value`, autocomplete: "off", inputmode: "decimal",
        oninput: (e) => keepRows((now) => (now[i].value = e.target.value.trim())) }),
      el("input", { type: "text", value: row.units, placeholder: "units", "aria-label": `${row.name}: units`, autocomplete: "off", spellcheck: "false",
        oninput: (e) => keepRows((now) => (now[i].units = e.target.value.trim())) }))));
    const kept = state.find[model()];
    $("find").replaceChildren(...finds.map((f) => el("option", { value: f.name, title: f.words, selected: f.name === kept }, f.name)));
    $("values").replaceChildren();
    asked++; // an answer on its way is for the form as it was
  }

  function drawValues({ rows: found, source, message }) {
    $("values").replaceChildren(
      ...(message ? [el("p", { class: "error" }, message)] : []),
      ...(found.length ? [el("table", {}, ...found.map((r) => el("tr", { class: r.given ? "given" : "" },
        el("th", { scope: "row", title: r.words }, ...long(r.name)), el("td", { class: "symbol" }, r.symbol ?? ""), el("td", { class: "value" }, r.text))))] : []),
      ...(source ? [drawn(source, { class: "sources" })] : []));
  }

  function drawWhat() {
    $("what").value = state.what;
    $("finding").hidden = $("withMagic").hidden = state.what !== "lookup";
  }

  $("kind").addEventListener("change", () => {
    state.kind = $("kind").value;
    find();
  });
  $("what").addEventListener("change", () => {
    state.what = $("what").value;
    save();
    drawWhat();
  });
  $("find").addEventListener("change", () => {
    state.find[model()] = $("find").value;
    save();
  });
  $("state").addEventListener("submit", (e) => {
    e.preventDefault();
    if (!item) return;
    $("values").replaceChildren(el("p", { class: "hint" }, item.labels?.busy ?? WORDS.busy));
    page.ask("state", ++asked, { id: item.id, model: model(), given: given() });
  });
  $("results").classList.add("lines");
  drawWhat();
  page.keep("magic");
  page.ready();
})();
