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
h_1 = water.specific_enthalpy(temperature=T_1, pressure=p_1)
s_1 = water.specific_entropy(temperature=T_1, pressure=p_1)
h_2s = water.specific_enthalpy(pressure=p_2, specific_entropy=s_1)
Wdot_t = (eta_t*mdot*(h_1 - h_2s)).to("MW")
