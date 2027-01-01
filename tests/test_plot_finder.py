"""What an editor's Plots view shows (kilojoule._plot_finder): the list of
plots, one drawn from what's typed, and the code that draws it in a notebook"""

import base64

import pytest

import kilojoule
from kilojoule import _plot_finder as plots
from kilojoule import snippets
from kilojoule.snippets._syntax import stops, text_of
from kilojoule.units import Quantity

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def units(setup_undone):
    import matplotlib

    matplotlib.use("Agg")
    kilojoule.setup("thermo", T="degC", quiet=True)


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
    assert [p.category for p in listed] == sorted((p.category for p in listed), key=["Property diagrams", "Properties", "Fluid flow", *plots.SNIPPETS].index)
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


# -------------------------------------------------------------- fluid flow

FLOW = ("flow_field", "nozzle", "oblique_chart", "fanno_line", "rayleigh_line", "pump_system", "grade_lines", "water_profile",
        "channel_energy", "bend_force", "pipe_profile", "wall_law", "turbulent_pipe")


@pytest.mark.parametrize("id", FLOW)
def test_a_fluid_flow_plot_is_drawn_and_its_code_draws_the_same_tool(id):
    import matplotlib.pyplot as plt

    plot = plots.get(id)
    assert plot.category == "Fluid flow" and plot in plots.find("fluid flow")
    before = plt.get_fignums()
    told = plots.draw(plot)
    picture(told)
    assert told["message"] and plt.get_fignums() == before
    snippet = plots.code(plot, None, "kj", (), ())
    assert snippet.endswith("$0") and not stops(snippet.removesuffix("$0"))
    made = {"kj": kilojoule, "Quantity": Quantity}
    exec(text_of(snippet), made)  # noqa: S102  (the plot's own lines)
    for figure in set(plt.get_fignums()) - set(before):
        plt.close(figure)
    tool = made[{"flow_field": "flow", "nozzle": "nozzle", "oblique_chart": "shock", "fanno_line": "pipe", "rayleigh_line": "duct",
                 "pump_system": "line", "grade_lines": "line", "water_profile": "profile", "channel_energy": "canal",
                 "bend_force": "bend", "pipe_profile": "flow", "wall_law": "wall", "turbulent_pipe": "profile"}[id]]
    assert type(tool).__name__ == {"flow_field": "Field", "nozzle": "Nozzle", "oblique_chart": "ObliqueShock", "fanno_line": "Fanno",
                                   "rayleigh_line": "Rayleigh", "pump_system": "System", "grade_lines": "System",
                                   "water_profile": "Profile", "channel_energy": "Channel", "bend_force": "Bend",
                                   "pipe_profile": "PipeFlow", "wall_law": "Wall", "turbulent_pipe": "PipeProfile"}[id]


def test_the_law_of_the_wall_is_drawn_for_a_plate_or_a_pipe():
    law, pipe = plots.get("wall_law"), plots.get("turbulent_pipe")
    told = plots.draw(law)
    assert picture(told) and told["message"].startswith("The friction velocity is 0.80644 m/s. A y+ of 1 is 0.0186 mm from the wall")
    assert "friction velocity is 0.088" in plots.draw(law, {"wall": "pipe", "U": "2 m/s", "size": "10 cm", "rho": "998 kg/m^3",
                                                           "mu": "1 mPa*s", "y": ""})["message"]
    code = text_of(plots.code(law, None, "kilo"))
    assert code == ('wall = kilo.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=Quantity(1.2, "kg/m^3"), '
                    'mu=Quantity(18, "uPa*s"))\nwall.plot(y=Quantity([0.05, 2], "mm"))')
    assert text_of(plots.code(law, {"wall": "pipe", "y": ""})).endswith("mu=Quantity(18, \"uPa*s\"))\nwall.plot()")
    assert "by the law of the wall and 2.449 m/s by the power law" in plots.draw(pipe)["message"]
    assert text_of(plots.code(pipe)).startswith('profile = kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), ')
    assert ", n=9)" in text_of(plots.code(pipe, {"n": "9"})) and ", n=" not in text_of(plots.code(pipe))
    for plot, typed, why in ((law, {"y": "2"}, "isn't distances with their units"), (law, {"U": "20"}, "isn't in units such as m/s"),
                             (pipe, {"V": "1 cm/s"}, "isn't turbulent"), (law, {"y": "2 kg"}, "isn't in units such as m")):
        told = plots.draw(plot, typed)
        assert told["picture"] == "" and why in told["message"], told
        with pytest.raises(ValueError, match=why):
            plots.code(plot, typed)


def test_a_bend_and_a_liquid_that_isn_t_newtonian_are_drawn_from_what_s_typed():
    bend, profile = plots.get("bend_force"), plots.get("pipe_profile")
    assert plots.draw(bend)["message"] == ("The fluid pushes on the bend with 12.437 kN, at -26.109 deg from the way it comes in; "
                                           "it leaves at 133.77 kPa.")
    nozzle = {"angle": "0 deg", "D_in": "10 cm", "D_out": "4 cm", "Q": "20 L/s", "p_in": "120 kPa", "p_out": "0 kPa"}
    assert "0.67563 kN, at 0 deg" in plots.draw(bend, nozzle)["message"]
    code = text_of(plots.code(bend, {**nozzle, "K": "0.1"}, "kilo"))
    assert code.startswith('bend = kilo.pipes.Bend(angle=Quantity(0, "deg"), D_in=Quantity(10, "cm"), D_out=Quantity(4, "cm"),')
    assert code.endswith('p_in=Quantity(120, "kPa"), p_out=Quantity(0, "kPa"), K=0.1)\nbend.plot()')
    assert "p_out" not in text_of(plots.code(bend)) and ", K=" not in text_of(plots.code(bend))
    assert plots.draw(profile)["message"].startswith("Laminar, at a Reynolds number of 56.68: a pressure drop of 61.5")
    plastic = plots.draw(profile, {"model": "Bingham plastic", "rho": "1200 kg/m^3"})
    assert picture(plastic) and "with a plug of radius" in plastic["message"]
    assert text_of(plots.code(profile)).startswith('fluid = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))')
    assert "kj.rheology.Bingham(tau_y=Quantity(8, \"Pa\"), mu_p=Quantity(20, \"mPa*s\")" in text_of(plots.code(profile, {"model": "Bingham plastic"}))
    for plot, typed, why in ((bend, {"angle": "90"}, "isn't in units such as deg"), (profile, {"Q": "30 L/s"}, "The flow is turbulent"),
                             (profile, {"model": "Bingham plastic", "Q": "10 L/s"}, "isn't laminar"), (profile, {"n": "0"}, "must be positive")):
        told = plots.draw(plot, typed)
        assert told["picture"] == "" and why in told["message"], told
        with pytest.raises(ValueError, match=why):
            plots.code(plot, typed)


def test_an_open_channel_is_drawn_from_its_section_and_its_flow():
    surface, energy = plots.get("water_profile"), plots.get("channel_energy")
    told = plots.draw(surface)
    assert picture(told) and told["message"].startswith("An M1 profile: 821.56 m upstream, to a depth of 1.0258 m.")
    assert "normal depth 1.0157 m" in told["message"]
    steep = plots.draw(surface, {"section": "rectangle", "b": "4 m", "Q": "12 m^3/s", "n": "0.013", "slope": "0.02", "y": "0.8 m"})
    assert steep["message"].startswith("An S2 profile") and "downstream" in steep["message"]
    flat = plots.draw(surface, {"slope": "0", "y": "0.3 m"})
    assert flat["message"].startswith("An H3 profile") and "no normal depth" in flat["message"]
    assert "with the same specific energy is" in plots.draw(energy)["message"]
    assert "jump goes to a depth of" in plots.draw(energy, {"pair": "hydraulic jump"})["message"]
    code = text_of(plots.code(surface, {"section": "circle", "b": "1.2 m", "Q": "1 m^3/s", "n": "0.013", "slope": "0.002",
                                        "y": "0.9 m", "to": "0.7 m"}, "kilo"))
    assert code == ('canal = kilo.channels.Channel(kilo.channels.Circle(D=Quantity(1.2, "m")), Q=Quantity(1, "m^3/s"), n=0.013, '
                    'slope=0.002)\nprofile = canal.profile(Quantity(0.9, "m"), to=Quantity(0.7, "m"))\nprofile.plot()')
    assert text_of(plots.code(energy, {"pair": "hydraulic jump"})).endswith('jump = canal.jump(Quantity(0.4, "m"))\njump.plot()')
    assert "kj.channels.Triangle(z=2)" in text_of(plots.code(energy, {"section": "triangle"}))
    for plot, typed, why in ((surface, {"y": "1.6"}, "isn't in units such as m"), (surface, {"to": "0.8 m"}, "stays between"),
                             (energy, {"pair": "hydraulic jump", "y": "1.5 m"}, "supercritical"), (surface, {"n": "rough"}, "isn't a number"),
                             (surface, {"slope": "0"}, "no end of its own")):
        told = plots.draw(plot, typed)
        assert told["picture"] == "" and why in told["message"], told
        with pytest.raises(ValueError, match=why):
            plots.code(plot, typed)


def test_a_pump_on_a_pipe_line_is_drawn_from_its_curve_s_points():
    curves = plots.get("pump_system")
    assert plots.draw(curves)["message"] == ("The pump runs at 23.289 l/s against a head of 23.729 m, of which 11.729 m is lost "
                                             "in the pipe.")
    # two pumps move more; a smooth pipe with no lift loses less
    one = float(plots.draw(curves)["message"].split()[4])
    assert float(plots.draw(curves, {"pumps": "two in parallel"})["message"].split()[4]) > one
    assert float(plots.draw(curves, {"roughness": "0 mm", "static": "0 m"})["message"].split()[4]) > one
    code = text_of(plots.code(curves, {"pumps": "two in series", "Q": "0 15 30 m^3/h", "H": "40, 33, 13 m"}, "kilo"))
    assert code.startswith('pipe = kilo.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)')
    assert 'pump = kilo.pipes.Pump(Q=Quantity([0, 15, 30], "m^3/h"), H=Quantity([40, 33, 13], "m"))' in code
    assert code.endswith("line.solve(pump=pump.in_series(2))\nline.plot()")
    assert text_of(plots.code(plots.get("grade_lines"))).endswith("line.solve(pump=pump)\nline.plot_grade_lines()")
    for typed, why in (({"Q": "0, 10, 20 L/s"}, "3 flow rates and 4 heads"), ({"H": "40, 37, 28, 13"}, "isn't in units such as m"),
                       ({"Q": "10 L/s", "H": "30 m"}, "give two values or more"), ({"static": "60 m"}, "can't start a flow"),
                       ({"D": "10"}, "isn't in units such as m"), ({"K": "four"}, "isn't a number")):
        told = plots.draw(curves, typed)
        assert told["picture"] == "" and why in told["message"], told
        with pytest.raises(ValueError, match=why):
            plots.code(curves, typed)


def test_a_flow_field_is_read_as_mathematics_only():
    field = plots.get("flow_field")
    turning = plots.draw(field, {"u": "-3*y", "v": "3*x", "x": "-2, 2", "y": "-2 2", "vectors": "yes", "color": "speed"})
    picture(turning)
    assert turning["message"] == "It has vorticity."
    swelling = plots.draw(field, {"u": "x", "v": "y"})
    assert picture(swelling) and swelling["message"].startswith("Its velocity has a divergence")
    for typed, why in (({"u": "__import__('os').getcwd()"}, "u: its functions are"), ({"u": "a*x"}, "'a' isn't x, y, pi"),
                       ({"v": "x.real"}, "v: write it with numbers"), ({"u": "3*"}, "isn't an expression"),
                       ({"x": "0"}, "x: give two numbers"), ({"x": "5, 1"}, "the first has to be the lower"),
                       ({"velocity": "kg"}, "Give units of a velocity")):
        told = plots.draw(field, typed)
        assert told["picture"] == "" and why in told["message"], told
    code = text_of(plots.code(field, {"u": "10 + 0.64*x/(x^2 + y^2)", "v": "sin(pi*x)", "x": "-1 1", "streamlines": "9"}, "kilo"))
    assert code.startswith("import sympy\n\nx = kilo.Variable('m', name='x')")
    assert "u = Quantity(10 + 0.64 * x_ / (x_ ** 2 + y_ ** 2), 'm/s')" in code and "v = Quantity(sympy.sin(sympy.pi * x_), 'm/s')" in code
    assert code.endswith("flow.plot(x=(-1, 1), y=(-5, 5), streamlines=9)")


def test_the_compressible_plots_take_a_gas_by_name_or_by_its_ratio_of_specific_heats():
    nozzle = plots.get("nozzle")
    assert plots.draw(nozzle)["message"] == "Shock in the nozzle: Mach 0.3803 at the exit, 1.1667 kg/s."
    converging = {"gas": "1.4", "A_exit": "", "p_back": "100 kPa"}
    assert plots.draw(nozzle, converging)["message"] == "Choked: Mach 1 at the exit."
    code = text_of(plots.code(nozzle, converging))
    assert code.startswith("nozzle = kj.compressible.Nozzle(1.4, T_0=Quantity(300, \"K\")") and "A_exit" not in code
    # the gas the notebook already has isn't loaded again
    cells = ("air = kilo.idealgas.Properties('air')",)
    assert text_of(plots.code(plots.get("fanno_line"), None, "kilo", cells)).startswith("pipe = kilo.compressible.Fanno(air, Ma=0.3")
    assert text_of(plots.code(plots.get("fanno_line"), None, "kilo")).startswith('air = kilo.idealgas.Properties("air")\npipe = ')
    assert "A shock stands 0.55074 m from the inlet." in plots.draw(plots.get("fanno_line"), {"Ma": "3", "L": "2 m"})["message"]
    assert "strong=True" in text_of(plots.code(plots.get("oblique_chart"), {"shock": "strong"}))
    for id, typed, why in (("oblique_chart", {"theta": "30 deg"}, "stands off the body"), ("oblique_chart", {"theta": "10"}, "isn't in units such as deg"), ("nozzle", {"gas": "unobtainium"}, "no ideal gas named"),
                           ("nozzle", {"p_0": "500"}, "isn't in units such as kPa"), ("rayleigh_line", {"q": "9000 kJ/kg"}, "more heat than"),
                           ("fanno_line", {"gas": "0.9"}, "above 1")):
        told = plots.draw(plots.get(id), typed)
        assert told["picture"] == "" and why in told["message"], told
        with pytest.raises(ValueError, match=why):
            plots.code(plots.get(id), typed)
