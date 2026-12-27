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
h_fg = water.h(T=T_f, x=1) - water.h(T=T_f, x=0)
c_p = air.c_p(T=T_f)
mu = oil.mu(T=T_f)
k = copper.k(T=T_f)
