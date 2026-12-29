# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
%config InlineBackend.figure_formats = ['png']
water = kj.realfluid.Properties("water")
# %% show: cycle-states
pressure[1], quality[1] = Quantity(10, "kPa"), 0                 # saturated liquid into the pump
kj.states.fix(1, water)
pressure[2], specific_entropy[2] = Quantity(3, "MPa"), specific_entropy[1]               # pumped at constant entropy
kj.states.fix(2, water)
pressure[3], temperature[3] = pressure[2], Quantity(400, "degC")            # boiled and superheated
kj.states.fix(3, water)
pressure[4], specific_enthalpy[4] = pressure[1], specific_enthalpy[3] - 0.85*(specific_enthalpy[3] - water.specific_enthalpy(pressure=pressure[1], specific_entropy=specific_entropy[3]))   # an 85% turbine
kj.states.fix(4, water)
kj.states.display();
# %% show: cycle-efficiency
%%kilojoule
w_net = (specific_enthalpy[3] - specific_enthalpy[4]) - (specific_enthalpy[2] - specific_enthalpy[1])
q_in = specific_enthalpy[3] - specific_enthalpy[2]
eta_th = (w_net/q_in).to("percent")  #[sigfigs=3]
# %% show: cycle-diagram
Ts = water.Ts_diagram()
for state in [1, 2, 3, 4]:
    Ts.plot_state(kj.states[state])
Ts.plot_process(kj.states[1], kj.states[2], path="isentropic")
Ts.plot_process(kj.states[2], kj.states[3], path="isobaric")
Ts.plot_process(kj.states[3], kj.states[4], path="nonideal")
Ts.plot_process(kj.states[4], kj.states[1], path="isobaric");
