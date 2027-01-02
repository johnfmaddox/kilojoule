"""The steps of a pipe system and of a pipe network: the lines of a
``%%kilojoule`` cell that find by hand what :mod:`kilojoule.pipes`'s
tools found, with the formula library's formulas, and what was solved
numerically said in words
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from . import _tools

if TYPE_CHECKING:
    from .display._steps import Steps
    from .pipes import Bend, Network, Pipe, System


def friction_factor(pipe: Pipe, Re: str = "Re_D", epsilon: str = "epsilon", D: str = "D") -> str:
    """The call of the library's formula that `pipe`'s friction factor is
    from, with its Reynolds number, roughness and diameter by their names"""
    if pipe.friction == "Colebrook":
        return f"kj.formulas.moody_friction_factor(Re_D={Re}, epsilon={epsilon}, D={D})"
    return f"kj.formulas.churchill_friction_factor(Re_D={Re}, e_D=({epsilon}/{D}).to(''))"


def _pipe_lines(k: int, flow: str, pipe: Pipe) -> list[str]:
    """The lines that find `pipe`'s head loss, number `k`, at the flow
    named `flow`"""
    return [f"V_{k} = ({flow}/(pi*D_{k}**2/4)).to('m/s')",
            f"Re_{k} = (rho*V_{k}*D_{k}/mu).to('')",
            f"f_{k} = {friction_factor(pipe, f'Re_{k}', f'epsilon_{k}', f'D_{k}')}",
            f"h_{k} = kj.formulas.head_loss(f=f_{k}, L=L_{k}, D=D_{k}, K_sum=K_{k}, V=V_{k})"]


def system_steps(system: System) -> Steps:
    """The steps of a solved pipe system

    :param system: the system
    :returns: the steps
    """
    from .display._steps import Steps
    from .pipes import Pipe

    solution, asked, pump = system._solution, system._asked, system.pump
    given = {"rho": system.rho, "mu": system.mu, "pi": math.pi, "Vdot": system.Q}
    number = {}
    for index, (pipe, _, _) in enumerate(system._pipes):
        k = index + 1
        number[id(pipe)] = k
        given.update({f"L_{k}": pipe.L, f"D_{k}": pipe.D, f"epsilon_{k}": pipe.roughness, f"K_{k}": pipe.K})
    lines = ['"**A pipe system.** Between the surface the liquid is taken from and the one it is delivered to, the '
             'mechanical energy balance gives the head the flow takes, the system\'s head: the static head, and the head '
             'lost on the way."', "#= formulas.system_head",
             '"The head a pipe loses is its friction and its fittings\' losses, with the friction factor from the '
             'Reynolds number and the relative roughness:"', "#= formulas.head_loss"]
    if asked == "pump":
        lines += ['"A pump runs where the head it gives is the head the system takes:"', "#= formulas.pump_operating_point",
                  '"Both heads depend on the flow rate, and the friction factor with them, so the flow rate has no closed '
                  'form. It was found by Brent\'s method, which closes in on the flow rate where the pump\'s head less '
                  'the system\'s is zero:"', _tools.results([("flow rate", system.Q)])]
    elif asked == "head":
        lines += ['"The head lost depends on the flow rate through the velocity and the friction factor at once, so the '
                  'flow rate a head drives has no closed form. It was found by Brent\'s method, which closes in on the '
                  'flow rate where the system\'s head is the head given:"', _tools.results([("flow rate", system.Q)])]
    lines.append('"At that flow rate, pipe by pipe:"' if asked != "Q" else '"At the flow rate given, pipe by pipe:"')
    total = []
    suction = []
    for place, element in enumerate(system.elements):
        before = place < system.pump_after
        if isinstance(element, Pipe):
            k = number[id(element)]
            lines += _pipe_lines(k, "Vdot", element)
            total.append(f"h_{k}")
            if before:
                suction.append(f"h_{k}")
            continue
        lines += ['"The next pipes are in parallel: the flow divides among the branches so that each loses the same '
                  'head."', "#= formulas.pipes_in_parallel",
                  '"Each branch\'s share isn\'t known beforehand. The shares were found by Brent\'s method, so that the '
                  'branches lose the same head and their flows add up to the whole:"']
        rows, first = [], None
        for b, branch in enumerate(element.branches):
            k0 = number[id(branch[0])]
            share = solution["Q_pipes"][k0 - 1]
            given[f"Vdot_{k0}"] = share
            rows.append((f"branch {b + 1}", share))
        lines.append(_tools.results(rows))
        for b, branch in enumerate(element.branches):
            k0 = number[id(branch[0])]
            for pipe in branch:
                lines += _pipe_lines(number[id(pipe)], f"Vdot_{k0}", pipe)
            if b == 0:
                first = [f"h_{number[id(pipe)]}" for pipe in branch]
        lines.append('"The head lost between the two ends is the same by any branch; by the first:"')
        total += first
        if before:
            suction += first
    if len(system._pipes) > 1:
        lines += ['"Pipes in series add their head losses:"', "#= formulas.pipes_in_series"]
    lines.append(f"h_L = {' + '.join(total)}")
    given["z_2"] = system.static_head
    if _tools.number(system.pressure_rise, "Pa"):
        given.update(p_1=system.p_source, p_2=system.p_source + system.pressure_rise)
        lines.append("h_sys = kj.formulas.system_head(z_2=z_2, p_1=p_1, p_2=p_2, rho=rho, h_L=h_L)")
    else:
        lines.append("h_sys = kj.formulas.system_head(z_2=z_2, rho=rho, h_L=h_L)")
    if pump is not None:
        plain = "H0" in pump._given and not pump._made
        if plain:
            given.update(h_0=pump._given["H0"], Vdot_max=pump._given["Qmax"])
            lines += ['"The pump\'s head at that flow rate, from its curve, is the same:"',
                      "h_pump = kj.formulas.pump_curve_parabola(h_0=h_0, Vdot=Vdot, Vdot_max=Vdot_max)"]
        else:
            how = ("the parabola fitted by least squares through the points of its curve" if "Q" in pump._given
                   else "the parabola between its shutoff head and its largest flow")
            made = f", {pump._made}" if pump._made else ""
            lines += [f'"The pump\'s head at that flow rate is the same. It is from {how}{made}:"',
                      _tools.results([("pump head", pump.head(system.Q))])]
        if system._has("power"):
            given["eta"] = system.efficiency
            lines += ['"The power to the pump\'s shaft, with its efficiency at that flow rate, from its curve:"',
                      "Wdot = kj.formulas.pump_power(rho=rho, Vdot=Vdot, h_pump=h_sys, eta=eta).to('kW')"]
    else:
        lines += ['"The power the flow takes up, which a pump would supply at an efficiency of 1:"',
                  "Wdot = kj.formulas.pump_power(rho=rho, Vdot=Vdot, h_pump=h_sys).to('kW')"]
    if system._has("NPSH_a"):
        given.update(p_source=system.p_source, p_v=system.p_vapor, z_pump=system.z_pump)
        lines.append('"**The suction head.** At the pump\'s inlet the head above the liquid\'s vapor pressure is what '
                     'the source\'s pressure gives, less the pump\'s height above the source and the head lost on the '
                     'way to it:"')
        lines.append(f"h_suction = {' + '.join(suction)}" if suction else "h_suction = Quantity(0, 'm')")
        lines.append("NPSH = kj.formulas.npsh_from_source(p_source=p_source, p_v=p_v, rho=rho, z_pump=z_pump, "
                     "h_suction=h_suction)")
        if system._has("NPSH_r"):
            verdict = ("which is less than the head available, so the liquid doesn't boil at the inlet"
                       if not system.cavitates else
                       "which is more than the head available: the liquid boils at the inlet, and the pump cavitates")
            lines.append(f'"The pump requires {_tools.said(system.NPSH_required)} at that flow rate, {verdict}."')
    return Steps("\n".join(lines), given)


def _word(name: str) -> str:
    """A pipe's or a place's name as part of a variable's"""
    return re.sub(r"\W+", "_", name).strip("_") or "x"


def network_steps(net: Network) -> Steps:
    """The steps of a solved pipe network: the balances it satisfies,
    how it was solved, what was found, and a check of one pipe

    :param net: the network
    :returns: the steps
    """
    from .display._steps import Steps

    flows, heads = net.flows, net.heads
    junctions = [name for name, node in net._nodes.items() if "demand" in node]
    given = {"rho": net.rho, "mu": net.mu, "pi": math.pi}
    lines = ['"**A pipe network.** At every junction the flows balance, and around every loop the head losses, counted '
             'with the direction of travel, add up to nothing:"', "#= formulas.node_continuity",
             "#= formulas.loop_head_balance",
             '"Each pipe\'s head loss follows from its flow, with the friction factor from its Reynolds number and '
             'relative roughness:"', "#= formulas.head_loss",
             f'"**How it was solved.** The unknowns are the heads at the {len(junctions)} '
             f'junction{"s" if len(junctions) != 1 else ""}. With a head at each of its ends, a pipe carries the flow '
             'whose head loss is the difference between them (found by Brent\'s method, since the friction factor changes '
             'with the flow), so any set of heads satisfies the loop balances already. The heads were then changed all '
             'together, by Powell\'s hybrid of Newton\'s method, until the flows balance at every junction."',
             '"By hand, the Hardy Cross method does the same a loop at a time: start with flows that balance at the '
             'junctions, and add to each loop\'s flows the correction"', "#= formulas.hardy_cross_correction",
             '"until the corrections are small."',
             _tools.results([(f"flow in {name}", flows[name]) for name, *_ in net._links]
                            + [(f"head at {name}", heads[name]) for name in junctions]),
             f'"The largest flow left unbalanced at a junction is {net.unbalanced:.1g} of the largest demand."']
    name, start, end, pipe = net._links[0]
    word = _word(name)
    given.update({f"Vdot_{word}": abs(flows[name]), f"L_{word}": pipe.L, f"D_{word}": pipe.D,
                  f"epsilon_{word}": pipe.roughness, f"K_{word}": pipe.K, f"H_{_word(start)}": heads[start],
                  f"H_{_word(end)}": heads[end]})
    lines += [f'"**Check.** Pipe {name} loses the head between its two ends:"',
              f"V_{word} = (Vdot_{word}/(pi*D_{word}**2/4)).to('m/s')",
              f"Re_{word} = (rho*V_{word}*D_{word}/mu).to('')",
              f"f_{word} = {friction_factor(pipe, f'Re_{word}', f'epsilon_{word}', f'D_{word}')}",
              f"h_{word} = kj.formulas.head_loss(f=f_{word}, L=L_{word}, D=D_{word}, K_sum=K_{word}, V=V_{word})",
              f"Delta_H = abs(H_{_word(start)} - H_{_word(end)})"]
    return Steps("\n".join(lines), given)


def bend_steps(bend: Bend) -> Steps:
    """The steps of the force on a bend

    :param bend: the bend
    :returns: the steps
    """
    from .display._steps import Steps

    given = {**{name: bend._given[name] for name in ("theta", "D_1", "D_2", "rho", "p_1", "K")}, "Vdot": bend._given["Q"],
             "pi": math.pi}
    lines = ['"**The force on a bend.** The fluid in the bend is the control volume. Its ends are pressed on by the '
             'fluid outside them, and the flow brings momentum in by one end and carries it out by the other. The force '
             'the bend\'s wall puts on the fluid makes up the balance, and the fluid pushes back on the bend with the '
             'opposite force:"', "#= formulas.pipe_bend_force_x", "#= formulas.pipe_bend_force_y",
             '"The velocities, from the flow rate and the two areas:"', "A_1 = (pi*D_1**2/4).to('m^2')",
             "A_2 = (pi*D_2**2/4).to('m^2')", "V_1 = (Vdot/A_1).to('m/s')", "V_2 = (Vdot/A_2).to('m/s')"]
    if bend.p_out_given:
        given["p_2"] = bend._given["p_2"]
        lines.append('"The pressure where the flow leaves is given."')
    else:
        lines += ['"The pressure where the flow leaves, from the energy balance between the two ends at one height'
                  + (", less the bend\'s loss" if _tools.number(bend._given["K"], "") else "") + ':"',
                  "p_2 = (kj.formulas.bernoulli(p_1=p_1, rho=rho, V_1=V_1, V_2=V_2) - K*rho*V_2**2/2).to('kPa')"
                  if _tools.number(bend._given["K"], "") else
                  "p_2 = kj.formulas.bernoulli(p_1=p_1, rho=rho, V_1=V_1, V_2=V_2).to('kPa')"]
    lines += ['"The force of the fluid on the bend:"',
              "F_x = kj.formulas.pipe_bend_force_x(p_1=p_1, A_1=A_1, rho=rho, Vdot=Vdot, V_1=V_1, p_2=p_2, A_2=A_2, V_2=V_2, "
              "theta=theta).to('kN')",
              "F_y = kj.formulas.pipe_bend_force_y(rho=rho, Vdot=Vdot, p_2=p_2, A_2=A_2, V_2=V_2, theta=theta).to('kN')",
              "F = (F_x**2 + F_y**2)**0.5",
              '"The supports of the bend, or the bolts of its flanges, hold it with the opposite force."']
    return Steps("\n".join(lines), given)
