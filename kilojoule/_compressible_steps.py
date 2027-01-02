"""The steps of a nozzle and of a duct with friction or heating: the
lines of a ``%%kilojoule`` cell that find by hand what
:mod:`kilojoule.compressible`'s tools found, with the formula library's
formulas
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _tools

if TYPE_CHECKING:
    from .compressible import Fanno, Nozzle, Rayleigh
    from .display._steps import Steps

_ISENTROPIC = "kj.formulas.isentropic_flow_ratio(Ma={}, gamma=gamma, property='{}')"


def nozzle_steps(tool: Nozzle) -> Steps:
    """The steps of a solved nozzle

    :param tool: the nozzle
    :returns: the steps
    """
    from .display._steps import Steps

    asked = tool._given
    given = {**tool._base(), "T_0": asked["T_0"], "p_0": asked["p_0"], "A_t": asked["A_t"], "p_b": asked["p_b"]}
    regime = tool.regime
    lines = ['"**A nozzle.** Up to a shock the flow loses nothing, so the reservoir\'s stagnation temperature and '
             'pressure hold along it, and the Mach number at each place follows from the area there."']
    if tool.converging:
        lines += ['"A nozzle that only converges is sonic at its exit at most. It is when the back pressure is at or '
                  'below the critical pressure, the pressure of a sonic flow:"',
                  "p_c = kj.formulas.critical_pressure_ratio(gamma=gamma)*p_0"]
        if regime == "subsonic":
            lines += ['"The back pressure is above it, so the flow is subsonic and leaves at the back pressure, at '
                      'the Mach number that goes with that pressure:"', "p_e = p_b",
                      "Ma_e = kj.formulas.isentropic_flow_ratio.evaluate('Ma', ratio=p_0/p_e, gamma=gamma, "
                      "property='pressure')"]
        else:
            lines += ['"The back pressure is below it: the nozzle is choked. The exit is sonic and at the critical '
                      'pressure, and the jet expands to the back pressure outside:"', "Ma_e = 1.0", "p_e = p_c"]
        area = "A_t"
    else:
        given["A_e"] = asked["A_e"]
        area = "A_e"
        lines += ['"The exit\'s area over the throat\'s:"', "A_ratio = (A_e/A_t).to('')",
                  '"With a sonic throat and no shock, two flows fill this nozzle: one subsonic after the throat, and '
                  'one supersonic."',
                  "Ma_sub = kj.formulas.nozzle_mach_subsonic(A_ratio=A_ratio, gamma=gamma)",
                  "Ma_sup = kj.formulas.nozzle_mach_supersonic(A_ratio=A_ratio, gamma=gamma)",
                  '"Their exit pressures are the highest back pressure at which the nozzle is choked, and the back '
                  'pressure it is designed for:"',
                  f"p_first = p_0/{_ISENTROPIC.format('Ma_sub', 'pressure')}",
                  f"p_design = p_0/{_ISENTROPIC.format('Ma_sup', 'pressure')}",
                  '"A normal shock at the exit of the supersonic flow would raise its pressure to"',
                  "p_second = p_design*kj.formulas.normal_shock(Ma_1=Ma_sup, gamma=gamma, property='pressure')"]
        if regime == "subsonic":
            lines += ['"The back pressure is above the first of these, so the throat isn\'t sonic: the flow is '
                      'subsonic throughout and leaves at the back pressure."', "p_e = p_b",
                      "Ma_e = kj.formulas.isentropic_flow_ratio.evaluate('Ma', ratio=p_0/p_e, gamma=gamma, "
                      "property='pressure')",
                      '"The throat that this flow would be sonic in is smaller than the nozzle\'s, and the Mach number '
                      'at the nozzle\'s throat follows from the ratio of the two:"',
                      "A_star = A_e/kj.formulas.area_mach_ratio(Ma=Ma_e, gamma=gamma)",
                      "Ma_t = kj.formulas.nozzle_mach_subsonic(A_ratio=A_t/A_star, gamma=gamma)"]
        elif regime == "shock in the nozzle":
            lines += ['"The back pressure is between the first and the last of these: too low for a subsonic flow '
                      'throughout, and too high for a supersonic flow to reach the exit. A normal shock stands in the '
                      'diverging part, and behind it the flow is subsonic and leaves at the back pressure."',
                      '"The shock lowers the stagnation pressure and widens the throat the flow would be sonic in, by '
                      'the same factor, since the same mass flows ahead of the shock and behind it. Their product is '
                      'therefore known, and it leaves one equation for the exit\'s Mach number:"',
                      "Ma_e = kj.formulas.nozzle_exit_mach_behind_shock(p_b=p_b, A_e=A_e, p_0=p_0, A_t=A_t, gamma=gamma)",
                      "p_e = p_b",
                      '"The stagnation pressure behind the shock, from that Mach number and the back pressure:"',
                      f"p_02 = p_b*{_ISENTROPIC.format('Ma_e', 'pressure')}",
                      '"The shock that loses that much stands where the Mach number is"',
                      "Ma_1 = kj.formulas.normal_shock.evaluate('Ma_1', ratio=p_02/p_0, gamma=gamma, "
                      "property='stagnation pressure')",
                      '"which is where the nozzle\'s area is"',
                      "A_s = (A_t*kj.formulas.area_mach_ratio(Ma=Ma_1, gamma=gamma)).to('cm^2')"]
        else:
            said = {"overexpanded": "The back pressure is between the last two: the flow is supersonic to the exit, "
                                    "where its pressure is below the back pressure. Oblique shocks outside the nozzle "
                                    "raise it.",
                    "design": "The back pressure is the design pressure: the flow is supersonic to the exit and "
                              "leaves at the back pressure, with no shock and no fan.",
                    "underexpanded": "The back pressure is below the design pressure: the flow is supersonic to the "
                                     "exit, where its pressure is still above the back pressure. Expansion fans "
                                     "outside the nozzle lower it."}[regime]
            lines += [f'"{said}"', "Ma_e = Ma_sup", "p_e = p_design"]
    lines += ['"The exit\'s temperature, from its Mach number:"',
              f"T_e = T_0/{_ISENTROPIC.format('Ma_e', 'temperature')}"]
    if tool.R is not None:
        lines += ["V_e = Ma_e*kj.formulas.speed_of_sound(gamma=gamma, R_gas=R, T=T_e)"]
        if tool.choked:
            lines += ['"The throat is sonic, so the flow rate is the most the reservoir can give through it, whatever '
                      'the back pressure:"',
                      "m_dot = kj.formulas.choked_mass_flow(A_t=A_t, p_0=p_0, T_0=T_0, gamma=gamma, R_gas=R)"]
        else:
            lines += ['"The flow rate, from the exit\'s Mach number and area:"',
                      f"m_dot = kj.formulas.nozzle_mass_flow(A={area}, Ma=Ma_e, p_0=p_0, T_0=T_0, gamma=gamma, R_gas=R)"]
        lines += ['"The thrust is the momentum the flow leaves with, and the exit\'s pressure above the back pressure '
                  'on the exit\'s area:"',
                  f"F = kj.formulas.nozzle_thrust(m_dot=m_dot, V_e=V_e, p_e=p_e, p_amb=p_b, A_e={area})"]
    return Steps("\n".join(lines), given)


def _across(name, formula="fanno_flow_ratio"):
    return (f"kj.formulas.{formula}(Ma=Ma_2, gamma=gamma, property='{name}')"
            f"/kj.formulas.{formula}(Ma=Ma_1, gamma=gamma, property='{name}')")


def _ends(tool, given):
    """The lines that turn a duct's ratios into its outlet's values"""
    lines = []
    if tool._has("p_2"):
        given.update(p_1=tool.p_1, T_1=tool.T_1)
        lines += ['"With the inlet\'s pressure and temperature, the outlet\'s:"', "p_2 = p_ratio*p_1",
                  "T_2 = T_ratio*T_1"]
    return lines


def fanno_steps(tool: Fanno) -> Steps:
    """The steps of a solved duct with friction

    :param tool: the duct
    :returns: the steps
    """
    from .display._steps import Steps

    asked = tool._given
    given = {**tool._base(), "f": asked["f"], "L": asked["L"], "D": asked["D"]}
    fast = _tools.number(tool.Ma_1, "") > 1
    branch = "(1, 100)" if fast else "(1e-4, 1)"
    lines = ['"**Fanno flow.** With friction on its wall and no heat transfer, a flow in a duct of constant area keeps '
             'its stagnation temperature and loses stagnation pressure, and its Mach number moves toward 1 from '
             'either side. What counts is the duct\'s friction length:"', "fL_D = (f*L/D).to('')"]
    if "Ma" not in asked:
        lines += ['"The duct is choked when the flow just reaches Mach 1 at its outlet, which is when the friction '
                  'length from the inlet\'s Mach number to Mach 1 is the duct\'s own:"',
                  "#= formulas.fanno_length",
                  "Ma_1 = kj.formulas.fanno_length.evaluate('Ma', fL_D=fL_D, gamma=gamma, bounds=(1e-4, 1))",
                  "Ma_2 = 1.0"]
    else:
        given["Ma_1"] = asked["Ma"]
        lines += ['"The friction length in which the inlet\'s flow would reach Mach 1:"',
                  "fL_star_1 = kj.formulas.fanno_length(Ma=Ma_1, gamma=gamma)"]
        if tool._has("x_shock"):
            given["x_s"] = tool.x_shock
            lines += ['"The duct is longer than that, and the flow is supersonic: it can\'t pass without a shock. A '
                      'normal shock stands where the subsonic flow behind it needs exactly the rest of the duct to '
                      'reach Mach 1 at the outlet. That place was found by Brent\'s method, from the three relations '
                      'that follow:"', _tools.results([("the shock's distance from the inlet, x_s", tool.x_shock)]),
                      '"The Mach number just ahead of the shock, with this much friction length still to go:"',
                      "fL_star_a = fL_star_1 - (f*x_s/D).to('')",
                      "Ma_a = kj.formulas.fanno_length.evaluate('Ma', fL_D=fL_star_a, gamma=gamma, bounds=(1, 100))",
                      '"and just behind it:"',
                      "Ma_b = kj.formulas.normal_shock(Ma_1=Ma_a, gamma=gamma, property='Mach number behind')",
                      '"The friction length from there to Mach 1 is the rest of the duct\'s:"',
                      "fL_star_b = kj.formulas.fanno_length(Ma=Ma_b, gamma=gamma)", "fL_rest = (f*(L - x_s)/D).to('')",
                      "Ma_2 = 1.0"]
        else:
            lines += ['"The duct is shorter, so the flow leaves with this much friction length still ahead of it, at '
                      'the Mach number that has it:"', "fL_star_2 = fL_star_1 - fL_D",
                      f"Ma_2 = kj.formulas.fanno_length.evaluate('Ma', fL_D=fL_star_2, gamma=gamma, bounds={branch})"]
    if tool._has("x_shock"):
        given.update(p_ratio=tool.p_ratio, T_ratio=tool.T_ratio, p_0_ratio=tool.p_0_ratio)
        lines += ['"The ratios across the whole duct are those to the shock, across it, and from it to the outlet, '
                  'multiplied:"',
                  _tools.results([("p_2/p_1", tool.p_ratio), ("T_2/T_1", tool.T_ratio), ("p_02/p_01", tool.p_0_ratio)])]
    else:
        lines += ['"Each property over its value at Mach 1 depends on the Mach number alone, so its ratio across the '
                  'duct is the ratio of two of those:"',
                  f"p_ratio = {_across('pressure')}", f"T_ratio = {_across('temperature')}",
                  f"p_0_ratio = {_across('stagnation pressure')}"]
    lines += _ends(tool, given)
    return Steps("\n".join(lines), given)


def rayleigh_steps(tool: Rayleigh) -> Steps:
    """The steps of a solved duct with heating

    :param tool: the duct
    :returns: the steps
    """
    from .display._steps import Steps

    asked = tool._given
    given = {**tool._base(), "Ma_1": asked["Ma"]}
    fast = _tools.number(tool.Ma_1, "") > 1
    branch = "(1, 100)" if fast else "(1e-6, 1)"
    lines = ['"**Rayleigh flow.** Heat added to a flow in a duct of constant area, without friction, raises its '
             'stagnation temperature, and its Mach number moves toward 1 from either side. The stagnation temperature '
             'over the one at which the flow would be sonic depends on the Mach number alone:"',
             "r_1 = kj.formulas.rayleigh_stagnation_temperature(Ma=Ma_1, gamma=gamma)"]
    if "q" in asked or "T_0_out" in asked:
        given["T_1"] = tool.T_1
        lines += ['"The inlet\'s stagnation temperature:"',
                  f"T_01 = T_1*{_ISENTROPIC.format('Ma_1', 'temperature')}"]
        if "q" in asked:
            given["q"] = asked["q"]
            lines += ['"The heat added raises it by the heat over the specific heat at constant pressure:"',
                      "c_p = (gamma*R/(gamma - 1)).to('kJ/kg/K')", "T_02 = T_01 + (q/c_p).to('K')"]
        else:
            given["T_02"] = asked["T_0_out"]
        lines += ['"The same ratio at the outlet, which is below 1, so the flow isn\'t choked, and the Mach number '
                  'that has it:"', "r_2 = r_1*(T_02/T_01).to('')",
                  f"Ma_2 = kj.formulas.rayleigh_stagnation_temperature.evaluate('Ma', ratio=r_2, gamma=gamma, bounds={branch})"]
        if tool.R is not None:
            if "q" not in asked:
                lines.append("c_p = (gamma*R/(gamma - 1)).to('kJ/kg/K')")
            lines += ['"The most heat this flow can take, which brings it to Mach 1:"',
                      "q_max = (c_p*(T_01/r_1 - T_01)).to('kJ/kg')"]
    else:
        lines += ['"The most heat the flow can take brings it to Mach 1, where that ratio is 1:"', "Ma_2 = 1.0"]
        if tool._has("T_1"):
            given["T_1"] = tool.T_1
            lines += [f"T_01 = T_1*{_ISENTROPIC.format('Ma_1', 'temperature')}", "T_02 = T_01/r_1"]
            if tool.R is not None:
                lines += ["c_p = (gamma*R/(gamma - 1)).to('kJ/kg/K')", "q_max = (c_p*(T_02 - T_01)).to('kJ/kg')"]
    lines += ['"Each property over its value at Mach 1 depends on the Mach number alone, so its ratio across the duct '
              'is the ratio of two of those:"',
              f"p_ratio = {_across('pressure', 'rayleigh_flow_ratio')}",
              f"T_ratio = {_across('temperature', 'rayleigh_flow_ratio')}",
              f"p_0_ratio = {_across('stagnation pressure', 'rayleigh_flow_ratio')}"]
    lines += _ends(tool, given)
    return Steps("\n".join(lines), given)
