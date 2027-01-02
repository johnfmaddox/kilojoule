"""
The plots of the fluids tools, saved as they are: a figure written with
``ax.figure.savefig(...)`` has its axis labels and its color bar whole,
without the cropping a notebook does when it shows one.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity  # noqa: E402

RHO, MU = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")


def canal():
    return kj.channels.Channel(kj.channels.Trapezoid(b=Quantity(3, "m"), z=2), Q=Quantity(20, "m^3/s"), n=0.015, slope=0.001)


def gel_flow():
    gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
    return kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m")).solve(Q=Quantity(2, "L/s"))


def line():
    pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.046, "mm"), K=4.5)
    system = kj.pipes.System(pipe, static_head=Quantity(12, "m"), rho=RHO, mu=MU)
    system.solve(pump=kj.pipes.Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(40, "L/s")))
    return system


def wing():
    x, y = kj.flow.naca4("2412", n=60, chord=Quantity(1, "m"))
    return kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))


def stream():
    return kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.source(Quantity(4, "m^2/s"))


def air():
    return kj.idealgas.Properties("Air")


PLOTS = {
    "a channel's specific energy": lambda: canal().plot(),
    "a water surface": lambda: canal().profile(Quantity(2, "m"), to=Quantity(1.8, "m")).plot(),
    "a velocity profile of a gel": lambda: gel_flow().plot(),
    "a pump on its system": lambda: line().plot(),
    "grade lines": lambda: line().plot_grade_lines(),
    "the law of the wall": lambda: kj.wall.Wall.of_pipe(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=RHO, mu=MU).plot(),
    "a turbulent pipe profile": lambda: kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=RHO,
                                                            mu=MU).plot(),
    "a flow field": lambda: stream().plot(x=(-0.4, 0.8), y=(-0.4, 0.4)),
    "a flow field over its speed": lambda: stream().plot(x=(-0.4, 0.8), y=(-0.4, 0.4), color="speed"),
    "the flow around an airfoil": lambda: wing().plot(streamlines=7),
    "an airfoil's pressure": lambda: wing().plot_pressure(),
    "an oblique shock chart": lambda: kj.compressible.ObliqueShock(air(), Ma=2.0, theta=Quantity(10, "deg")).plot(chart=True),
    "a Fanno line": lambda: kj.compressible.Fanno(air(), Ma=0.3, f=0.02, L=Quantity(5, "m"), D=Quantity(5, "cm")).plot(),
    "a Rayleigh line": lambda: kj.compressible.Rayleigh(air(), Ma=0.3, T_0_out=Quantity(600, "K"), T=Quantity(300, "K"),
                                                        p=Quantity(100, "kPa")).plot(),
}


@pytest.mark.parametrize("what", PLOTS)
def test_a_figure_saved_as_it_is_has_its_labels_whole(what):
    axes = PLOTS[what]()
    while not hasattr(axes, "figure"):
        axes = axes[0]
    figure = axes.figure
    figure.canvas.draw()
    box = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = figure.get_size_inches()
    try:
        assert max(-box.x0, -box.y0, box.x1 - width, box.y1 - height) < 0.01      # inches
    finally:
        plt.close(figure)
