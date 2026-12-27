# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
# %% show: setup-properties
water = kj.realfluid.Properties("water")             # CoolProp's equations of state
air = kj.idealgas.Properties("air")                  # NASA's fits for ideal gases
oil = kj.realfluid.Properties("SAE 40 engine oil")   # liquids CoolProp doesn't have
copper = kj.solid.Properties("copper")               # metals, alloys, building materials
# %% show: properties
%%kilojoule
T_f = Quantity(80, "degC")
h_fg = water.specific_enthalpy(temperature=T_f, quality=1) - water.specific_enthalpy(temperature=T_f, quality=0)
c_p = air.isobaric_specific_heat(temperature=T_f)
mu = oil.dynamic_viscosity(temperature=T_f)
k = copper.thermal_conductivity(temperature=T_f)
