# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
q_sun = Quantity(800, "W/m^2")
h = Quantity(12, "W/m^2/K")
epsilon = 0.9
sigma = kj.constants.stefan_boltzmann
T_air = Quantity(25, "degC")
T_sky = Quantity(-10, "degC")
tau = Quantity(35, "min")
T_room = Quantity(22, "degC")
# %% show: solve
%%kilojoule --solve numeric
T_s = Unknown("degC", bounds=(0, 200))
q_rad = epsilon*sigma*(T_s.to("K")**4 - T_sky.to("K")**4)
q_sun == h*(T_s - T_air) + q_rad
# %% show: ode
%%kilojoule --solve
t = kj.Variable("min")
T_c = Unknown("degC", of=t)
tau*kj.d(T_c)/kj.d(t) == -(T_c - T_room)
T_c(t=Quantity(0, "min")) == Quantity(88, "degC")
T_30 = T_c(Quantity(30, "min")).to("degC")
