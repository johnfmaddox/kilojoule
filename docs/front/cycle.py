# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
%config InlineBackend.figure_formats = ['png']
water = kj.realfluid.Properties("water")
# %% show: cycle-states
p[1], x[1] = Quantity(10, "kPa"), 0                 # saturated liquid into the pump
kj.states.fix(1, water)
p[2], s[2] = Quantity(3, "MPa"), s[1]               # pumped at constant entropy
kj.states.fix(2, water)
p[3], T[3] = p[2], Quantity(400, "degC")            # boiled and superheated
kj.states.fix(3, water)
p[4], h[4] = p[1], h[3] - 0.85*(h[3] - water.h(p=p[1], s=s[3]))   # an 85% turbine
kj.states.fix(4, water)
kj.states.display();
# %% show: cycle-efficiency
%%kilojoule
w_net = (h[3] - h[4]) - (h[2] - h[1])
q_in = h[3] - h[2]
eta_th = (w_net/q_in).to("percent")
# %% show: cycle-diagram
Ts = water.Ts_diagram()
for state in [1, 2, 3, 4]:
    Ts.plot_state(kj.states[state])
Ts.plot_process(kj.states[1], kj.states[2], path="isentropic")
Ts.plot_process(kj.states[2], kj.states[3], path="isobaric")
Ts.plot_process(kj.states[3], kj.states[4], path="nonideal")
Ts.plot_process(kj.states[4], kj.states[1], path="isobaric");
