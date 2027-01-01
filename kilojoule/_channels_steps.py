"""The steps of an open channel's results: the lines of a
``%%kilojoule`` cell that find by hand what :mod:`kilojoule.channels`'s
tools found, with the formula library's formulas, and what was solved
numerically said in words
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import _tools
from .units import Quantity

if TYPE_CHECKING:
    from .channels import Channel, Jump, Profile, State
    from .display._steps import Steps

_ZONES = {
    "M1": "above the normal depth, which is above the critical depth: an M1 profile, the backwater behind a dam or a "
          "weir on a mild slope. The flow is subcritical, and the depth falls toward the normal depth upstream",
    "M2": "between the normal depth and the critical depth below it: an M2 profile, the drawdown toward a free fall "
          "or a steeper reach on a mild slope. The flow is subcritical, and the depth rises toward the normal depth "
          "upstream",
    "M3": "below the critical depth, on a mild slope: an M3 profile, the flow from under a gate. It is supercritical, "
          "and the depth rises downstream toward the critical depth, where a jump must stand before it",
    "S1": "above the critical depth, which is above the normal depth: an S1 profile, the pool behind a dam on a steep "
          "slope. The flow is subcritical, and the depth falls upstream to the critical depth, where a jump brings "
          "the flow up to it",
    "S2": "between the critical depth and the normal depth below it: an S2 profile, the flow that speeds up down a "
          "steep slope. It is supercritical, and the depth falls downstream toward the normal depth",
    "S3": "below the normal depth, on a steep slope: an S3 profile, the flow from under a gate onto a steep slope. It "
          "is supercritical, and the depth rises downstream toward the normal depth",
    "C1": "above the critical depth, on a critical slope: a C1 profile, whose surface is nearly level",
    "C3": "below the critical depth, on a critical slope: a C3 profile, whose surface is nearly level",
    "H2": "above the critical depth, on a horizontal bed: an H2 profile. The flow is subcritical, and the depth falls "
          "downstream to the critical depth at a free fall",
    "H3": "below the critical depth, on a horizontal bed: an H3 profile, the flow from under a gate. It is "
          "supercritical, and the depth rises downstream toward the critical depth",
    "A2": "above the critical depth, on a bed that rises: an A2 profile. The flow is subcritical, and the depth falls "
          "downstream",
    "A3": "below the critical depth, on a bed that rises: an A3 profile. The flow is supercritical, and the depth rises "
          "downstream toward the critical depth",
}


def _section(channel: Channel, given: dict) -> str:
    """Puts the section's dimensions in `given`; gives the option its
    formulas take"""
    from .channels import Circle, Rectangle, Triangle

    section = channel.section
    if isinstance(section, Circle):
        given["D"] = section.D
        return "circle"
    given["b"] = Quantity(0, "m") if isinstance(section, Triangle) else section.b
    given["z"] = Quantity(0, "") if isinstance(section, Rectangle) else section.z
    return "trapezoid"


def _shape(kind: str, depth: str, tag: str, parts: str = "APB") -> list[str]:
    """The lines that find a section's area (A), wetted perimeter (P)
    and top width (B) at the depth named `depth`, into names that end in
    `tag`: the ones `parts` names"""
    if kind == "circle":
        lines = {"A": f"A_{tag} = kj.formulas.channel_flow_area(D=D, theta=theta_{tag}, section='circle')",
                 "P": f"P_{tag} = kj.formulas.channel_wetted_perimeter(D=D, theta=theta_{tag}, section='circle')",
                 "B": f"B_{tag} = kj.formulas.channel_top_width(D=D, theta=theta_{tag}, section='circle')"}
        return [f"theta_{tag} = kj.formulas.circular_section_angle(y={depth}, D=D)", *(lines[part] for part in parts)]
    lines = {"A": f"A_{tag} = kj.formulas.channel_flow_area(b=b, z=z, y={depth}, section='trapezoid')",
             "P": f"P_{tag} = kj.formulas.channel_wetted_perimeter(b=b, z=z, y={depth}, section='trapezoid')",
             "B": f"B_{tag} = kj.formulas.channel_top_width(b=b, z=z, y={depth}, section='trapezoid')"}
    return [lines[part] for part in parts]


def _flow_lines(kind: str, depth: str, tag: str) -> list[str]:
    """The lines from a depth to its specific energy and friction slope"""
    return [*_shape(kind, depth, tag, "AP"), f"R_{tag} = kj.formulas.hydraulic_radius(A=A_{tag}, P_w=P_{tag})",
            f"E_{tag} = kj.formulas.specific_energy_section(y={depth}, Vdot=Vdot, A=A_{tag})",
            f"S_f{tag} = kj.formulas.friction_slope_manning(n=n, Vdot=Vdot, A=A_{tag}, R_h=R_{tag})"]


def channel_steps(channel: Channel) -> Steps:
    """The steps of a channel's normal and critical depths

    :param channel: the channel
    :returns: the steps
    """
    from .display._steps import Steps

    found = channel._found()
    given = {"Vdot": channel.Q, "n": channel.n, "S_0": channel.slope, "y_c": found["y_c"]}
    kind = _section(channel, given)
    uniform = not math.isnan(float(found["y_n"].magnitude))
    lines = []
    if uniform:
        given["y_n"] = found["y_n"]
        lines += ['"**Uniform flow.** Where the depth stays the same along a channel, the bed\'s slope supplies just the '
                  'head that friction uses, and Manning\'s equation gives the velocity from the depth:"',
                  "#= formulas.manning",
                  '"The area and the hydraulic radius both change with the depth, so the depth that carries a flow rate, '
                  'the normal depth, has no closed form. It was found by Brent\'s method, which closes in on the depth '
                  'where the flow rate by Manning\'s equation is the one given:"',
                  _tools.results([("normal depth", found["y_n"])]), '"At that depth the flow rate comes back:"',
                  *_shape(kind, "y_n", "n", "AP"), "R_n = kj.formulas.hydraulic_radius(A=A_n, P_w=P_n)",
                  "V_n = kj.formulas.manning(n=n, R_h=R_n, S_0=S_0)", "Vdot_n = (V_n*A_n).to('m^3/s')"]
    else:
        lines.append('"**Uniform flow.** The bed doesn\'t fall, so no depth has the bed supply the head that friction uses: '
                     'the channel has no normal depth."')
    lines += ['"**Critical flow.** The flow is critical where its Froude number is 1, which is where its specific '
              'energy is least for the flow rate:"', "#= formulas.critical_flow",
              '"The area and the width of the surface change with the depth, so the critical depth was found by '
              'Brent\'s method too:"', _tools.results([("critical depth", found["y_c"])]),
              '"At that depth the flow rate comes back:"', *_shape(kind, "y_c", "c", "AB"),
              "Vdot_c = kj.formulas.critical_flow(A=A_c, B=B_c)"]
    if uniform:
        said = {"mild": "The normal depth is above the critical depth, so uniform flow is subcritical: the slope is mild.",
                "steep": "The normal depth is below the critical depth, so uniform flow is supercritical: the slope is steep.",
                "critical": "The normal depth is the critical depth: the slope is critical."}[channel.kind]
        lines.append(f'"{said}"')
    return Steps("\n".join(lines), given)


def state_steps(state: State) -> Steps:
    """The steps of the flow at a depth

    :param state: the state
    :returns: the steps
    """
    from .display._steps import Steps

    channel = state.channel
    given = {"Vdot": channel.Q, "n": channel.n, "y": state.y}
    kind = _section(channel, given)
    lines = ['"**The flow at a depth.** The section\'s area, wetted perimeter and surface width at the depth:"',
             *_shape(kind, "y", "s"), "R_h = kj.formulas.hydraulic_radius(A=A_s, P_w=P_s)", "V = (Vdot/A_s).to('m/s')",
             '"The Froude number compares the velocity with the speed of a small wave, which goes as the hydraulic '
             'depth, the area over the surface\'s width:"', "y_h = kj.formulas.hydraulic_depth(A=A_s, B=B_s)",
             "Fr = kj.formulas.froude_number(V=V, L=y_h)",
             f'"It is {"below 1: the flow is subcritical" if state.regime == "subcritical" else "above 1: the flow is supercritical" if state.regime == "supercritical" else "1: the flow is critical"}. '
             'The specific energy is the head above the bed, and the friction slope is the slope a uniform flow at '
             'this depth would need:"',
             "E_s = kj.formulas.specific_energy_section(y=y, Vdot=Vdot, A=A_s)",
             "S_f = kj.formulas.friction_slope_manning(n=n, Vdot=Vdot, A=A_s, R_h=R_h)"]
    return Steps("\n".join(lines), given)


def jump_steps(jump: Jump) -> Steps:
    """The steps of a hydraulic jump

    :param jump: the jump
    :returns: the steps
    """
    from .channels import Rectangle
    from .display._steps import Steps

    channel = jump.channel
    given = {"Vdot": channel.Q, "y_1": jump.y_1}
    kind = _section(channel, given)
    lines = ['"**A hydraulic jump.** A supercritical flow jumps to a subcritical one, and loses head in the turbulence '
             'of the jump. No force but the pressure acts along a short jump, so the flow\'s momentum function is the '
             'same on both sides:"', "#= formulas.momentum_function",
             '"Before the jump:"', *_shape(kind, "y_1", "1", "AB"), "V_1 = (Vdot/A_1).to('m/s')",
             "y_h1 = kj.formulas.hydraulic_depth(A=A_1, B=B_1)", "Fr_1 = kj.formulas.froude_number(V=V_1, L=y_h1)"]
    if isinstance(channel.section, Rectangle):
        lines += ['"In a rectangular channel the momentum balance has a closed form for the depth after the jump:"',
                  "y_2 = kj.formulas.hydraulic_jump(y_1=y_1, Fr_1=Fr_1)",
                  '"and the head lost follows from the two depths:"',
                  "h_L = kj.formulas.hydraulic_jump_head_loss(y_1=y_1, y_2=y_2)"]
    else:
        given["y_2"] = jump.y_2
        lines += ['"In this section the balance has no closed form. The depth after the jump was found by Brent\'s '
                  'method, which closes in on the depth above the critical depth whose momentum function is the one '
                  'before the jump:"', _tools.results([("depth after", jump.y_2)]),
                  '"The head lost is the difference of the specific energies on the two sides:"',
                  *_shape(kind, "y_2", "2", "A"), "E_1 = kj.formulas.specific_energy_section(y=y_1, Vdot=Vdot, A=A_1)",
                  "E_2 = kj.formulas.specific_energy_section(y=y_2, Vdot=Vdot, A=A_2)", "h_L = E_1 - E_2"]
    if "power" in jump._values:
        given["rho"] = jump.rho
        lines += ['"The power the jump dissipates is the flow\'s weight rate times the head lost:"',
                  "Wdot = kj.formulas.pump_power(rho=rho, Vdot=Vdot, h_pump=h_L).to('kW')"]
    return Steps("\n".join(lines), given)


def profile_steps(profile: Profile, rows: int = 8) -> Steps:
    """The steps of a gradually varied flow profile, by the direct step
    method

    :param profile: the profile
    :param rows: how many steps to divide its depths into
    :returns: the steps
    """
    from .channels import _flow
    from .display._steps import Steps

    if int(rows) != rows or rows < 1:
        raise ValueError("rows is a whole number of steps, 1 or more")
    rows = int(rows)
    channel = profile.channel
    Q, n, S, geometry, numbers = channel._numbers(channel._given())
    y_a, y_b = (_tools.number(value, "m") for value in (profile.y_start, profile.y_end))
    depths = np.linspace(y_a, y_b, rows + 1)
    given = {"Vdot": channel.Q, "n": channel.n, "S_0": channel.slope, "y_1": profile.y_start, "y_2": Quantity(float(depths[1]), "m")}
    kind = _section(channel, given)
    table = ["| y (m) | A (m²) | R_h (m) | V (m/s) | E (m) | S_f | mean S_f | Δx (m) | x (m) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    x, before = 0.0, None
    for depth in depths:
        flow = _flow(float(depth), Q, n, geometry, numbers)
        if before is None:
            step = mean = ""
        else:
            mean_slope = (flow["S_f"] + before["S_f"])/2
            length = (flow["E"] - before["E"])/(S - mean_slope)
            x += length
            step, mean = f"{length:.4g}", f"{mean_slope:.4g}"
        table.append(f"| {depth:.4g} | {flow['A']:.4g} | {flow['R']:.4g} | {flow['V']:.4g} | {flow['E']:.5g} | "
                     f"{flow['S_f']:.4g} | {mean} | {step} | {x:.5g} |")
        before = flow
    exact = _tools.number(profile.length, "m")
    off = abs(x - exact)/abs(exact)*100
    lines = ['"**Gradually varied flow.** Where the depth changes slowly along a channel, the pressure is hydrostatic '
             'and friction acts as it would in uniform flow at the local depth. The energy balance then gives the '
             'slope of the water surface:"', "#= formulas.gradually_varied_flow", "#= formulas.friction_slope_manning",
             f'"**The profile.** The depth given, {_tools.said(profile.y_start)}, is {_ZONES[profile.kind]}."',
             '"**How it was found.** The distance between two depths is the integral of dx/dy between them, which was '
             'evaluated by adaptive quadrature, from each of the profile\'s points to the next. By hand, the direct '
             'step method does the same in a few steps: across a step the specific energy changes by the bed\'s fall '
             'less friction\'s, with the friction slope taken as the mean of the two ends\':"', "#= formulas.direct_step",
             f'"The first of {rows} step{"s" if rows != 1 else ""}, in full:"',
             *_flow_lines(kind, "y_1", "1"), *_flow_lines(kind, "y_2", "2"), "S_f_mean = (S_f1 + S_f2)/2",
             "Delta_x = kj.formulas.direct_step(E_1=E_1, E_2=E_2, S_0=S_0, S_f_mean=S_f_mean)",
             '"Every step, with distances positive downstream:"', '"""\n' + "\n".join(table) + '\n"""',
             f'"The steps add up to {x:.5g} m. The integral gives {exact:.5g} m, which the steps are within '
             f'{off:.2g} % of; more steps bring the two together."']
    return Steps("\n".join(lines), given)
