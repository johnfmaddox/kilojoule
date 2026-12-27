# %% show: setup-turbine
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")

water = kj.realfluid.Properties("water")
mdot = Quantity(12, "kg/s")
T_1, p_1 = Quantity(400, "degC"), Quantity(3, "MPa")
p_2 = Quantity(10, "kPa")
eta_t = 0.85
# %% show: turbine
%%kilojoule
h_1 = water.h(T=T_1, p=p_1)
s_1 = water.s(T=T_1, p=p_1)
h_2s = water.h(p=p_2, s=s_1)
Wdot_t = (eta_t*mdot*(h_1 - h_2s)).to("MW")
