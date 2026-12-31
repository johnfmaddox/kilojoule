# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
# %% show: setup-uncertainty
steel = kj.solid.Properties("stainless steel 304")
# %% show: uncertainty
%%kilojoule
L = Quantity("3.00 ± 0.05 mm")
T_i = Quantity(85.0, "degC", uncertainty=0.1)
T_o = Quantity(82.5, "degC", uncertainty=0.1)
k = steel.thermal_conductivity(temperature=T_i)
q_flux = (k*(T_i - T_o)/L).to("kW/m^2")
# %% show: budget
q_flux.uncertainty_budget()
