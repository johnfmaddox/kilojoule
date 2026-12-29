"""What an editor's Plots view shows (kilojoule._plot_finder): the list of
plots, one drawn from what's typed, and the code that draws it in a notebook"""

import base64

import pytest

import kilojoule
from kilojoule import _plot_finder as plots
from kilojoule import params, snippets
from kilojoule.snippets._syntax import stops, text_of
from kilojoule.units import Quantity

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def units():
    import matplotlib

    matplotlib.use("Agg")
    saved = params._snapshot()
    kilojoule.setup("thermo", T="degC", quiet=True)
    yield
    params._restore(saved)


def picture(told):
    assert told["picture"].startswith("data:image/png;base64,"), told
    data = base64.b64decode(told["picture"].split(",", 1)[1])
    assert data.startswith(PNG) and len(data) > 5000
    return data


def test_the_list_has_the_diagrams_a_propertys_curve_and_the_snippets_that_plot():
    listed = plots.items()
    assert [p.id for p in listed][:8] == ["Ts", "pv", "ph", "hs", "Tv", "pT", "psychrometric", "curve"]
    assert len({p.id for p in listed}) == len(listed)
    from_snippets = {p.snippet.id for p in listed if p.snippet is not None}
    assert from_snippets == {s.id for s in snippets.load() if s.category in plots.SNIPPETS} and "line_plot" in from_snippets
    assert [p.category for p in listed] == sorted((p.category for p in listed), key=["Property diagrams", "Properties", *plots.SNIPPETS].index)
    assert [p.id for p in plots.find("h-s")] == ["hs"] and plots.find("no such plot") == []
    assert {"curve", "Ts"} <= {p.id for p in plots.find("temperature")}
    assert [f.name for f in plots.get("Ts").fields] == ["fluid", "states"] and plots.get("snippet:line_plot").fields == ()
    with pytest.raises(ValueError, match="no plot"):
        plots.get("nope")


@pytest.mark.parametrize("id, values", [
    ("Ts", {}), ("pv", {"fluid": "R134a"}), ("ph", {"fluid": "nitrogen"}), ("hs", {}), ("Tv", {}), ("pT", {"fluid": "CO2"}),
    ("Ts", {"fluid": "hydroxyl"}),  # a gas only NASA has: as an ideal gas
    ("psychrometric", {}), ("psychrometric", {"pressure": "85 kPa"}),
    ("curve", {}), ("curve", {"substance": "SAE 30 engine oil", "property": "mu", "units": "degC"}),
    ("curve", {"substance": "air", "property": "c_p", "from": "300", "to": "1500"}),
    ("curve", {"substance": "water", "property": "k", "from": "300", "to": "600"}),
    ("curve", {"substance": "black paint, Parsons", "property": "emissivity"}),
    ("curve", {"substance": "copper", "property": "isobaric specific heat"}),
])
def test_a_plot_is_drawn_from_whats_typed_and_leaves_no_figure_open(id, values):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    told = plots.draw(plots.get(id), values)
    picture(told)
    assert told["message"] == "" and plt.get_fignums() == before


@pytest.mark.parametrize("id, values, why", [
    ("Ts", {"fluid": "unobtainium"}, "no fluid named 'unobtainium'"),
    ("Ts", {"fluid": "copper"}, "no fluid named 'copper'"),
    ("psychrometric", {"pressure": "high"}, "'high' isn't a value with units"),
    ("curve", {"substance": "copper", "property": "x"}, "copper has no property 'x'"),
    ("curve", {"substance": "copper", "from": "500", "to": "400"}, "the first has to be the lower"),
    ("curve", {"substance": "copper", "from": "cold"}, "'cold' isn't a number"),
    ("curve", {"substance": "humid air"}, "the psychrometric chart shows them"),
])
def test_what_cant_be_drawn_says_why(id, values, why):
    told = plots.draw(plots.get(id), values)
    assert told["picture"] == "" and why in told["message"]


def test_the_notebooks_states_are_marked_where_its_table_is(monkeypatch):
    water = kilojoule.realfluid.Properties("water")
    table = {1: {"T": water.T(p=Quantity(10, "kPa"), x=0), "s": water.s(p=Quantity(10, "kPa"), x=0)}}
    monkeypatch.setattr(kilojoule, "states", table, raising=False)
    plain = picture(plots.draw(plots.get("Ts"), {"states": ""}, live=True))
    marked = plots.draw(plots.get("Ts"), {"states": "1"}, live=True)
    assert marked["message"] == "" and picture(marked) != plain
    # one the table doesn't have yet is said, and the rest are drawn
    told = plots.draw(plots.get("Ts"), {"states": "1, 7"}, live=True)
    assert told["message"] == "The states table has no specific entropy and temperature for 7 yet." and picture(told)
    # an editor's own Python has no table: said, not tried
    away = plots.draw(plots.get("Ts"), {"states": "1"})
    assert away["message"] == "The states are marked when the notebook draws it." and picture(away) == plain


def test_a_diagrams_code_loads_the_fluid_unless_the_notebook_has():
    ts = plots.get("Ts")
    assert plots.code(ts) == '${2:water} = kj.realfluid.Properties("water")\n${1:Ts} = ${2:water}.Ts_diagram()$0'
    have = ["import kilojoule as kj\nwater = kj.realfluid.Properties('Water')"]
    code = plots.code(ts, {"states": "1, 2, 3, 4"}, "kj", have)
    assert text_of(code) == "Ts = water.Ts_diagram()\nfor i in [1, 2, 3, 4]:\n    Ts.plot_state(kj.states[i])"
    assert stops(code) == {1: "Ts", 2: "water", 3: "[1, 2, 3, 4]", 0: ""}
    assert text_of(plots.code(plots.get("ph"), {"fluid": "R134a"}, "kilo")) == 'r134a = kilo.realfluid.Properties("R134a")\nph = r134a.ph_diagram()'
    assert "idealgas.Properties" in plots.code(plots.get("Ts"), {"fluid": "hydroxyl"})
    chart = plots.get("psychrometric")
    assert text_of(plots.code(chart)) == "humid_air = kj.humidair.Properties()\nchart = humid_air.psychrometric_chart()"
    assert text_of(plots.code(chart, {"pressure": "85 kPa", "states": "a b"})) == (
        'humid_air = kj.humidair.Properties(pressure=Quantity(85, "kPa"))\nchart = humid_air.psychrometric_chart()\n'
        'for i in ["a", "b"]:\n    chart.plot_state(kj.states[i])')
    with pytest.raises(ValueError, match="no fluid named"):
        plots.code(ts, {"fluid": "unobtainium"})


def test_a_curves_code_runs_and_draws_what_the_view_drew():
    import matplotlib.pyplot as plt

    curve = plots.get("curve")
    code = text_of(plots.code(curve))
    assert code.startswith('import numpy as np\nimport matplotlib.pyplot as plt\n\ncopper = kj.solid.Properties("copper")\n'
                           'T_plot = Quantity(np.linspace(100, 1300, 101), "K")\n')
    assert 'ax.set_ylabel("Thermal conductivity (W/K/m)")' in code and "copper.thermal_conductivity(temperature=T_plot)" in code
    assert code == text_of(plots.code(curve, {"property": "k"})) == text_of(plots.code(curve, {"property": "Thermal conductivity".lower()}))
    names = {"kj": kilojoule, "Quantity": Quantity}
    exec(code.replace("plt.show()", ""), names)
    line = names["ax"].lines[0]
    assert len(line.get_xdata()) == 101 and f"{line.get_ydata(orig=False)[0]:.0f}" == f"{kilojoule.solid.Properties('copper').k(T=Quantity(100, 'K')).magnitude:.0f}"
    plt.close("all")
    # with what the notebook has left out, and a fluid's pressure
    have = ["import numpy as np\nimport matplotlib.pyplot as plt\nwater = kj.realfluid.Properties('water')"]
    fluid = text_of(plots.code(curve, {"substance": "water", "property": "k", "from": "300", "to": "600"}, "kj", have, {"np", "plt", "kj"}))
    assert fluid.startswith('T_plot = Quantity(np.linspace(300, 600, 101), "K")\np_plot = Quantity(1, "atm")\n')
    assert "ax.plot(T_plot, water.thermal_conductivity(temperature=T_plot, pressure=p_plot))" in fluid
    exec(fluid.replace("plt.show()", ""), {**names, "np": __import__("numpy"), "plt": plt, "water": kilojoule.realfluid.Properties("water")})
    plt.close("all")
