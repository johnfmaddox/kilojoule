# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", quiet=True)
# %% show: hero
%%kilojoule
m = Quantity(1500, "kg")
V = Quantity(65, "mph")
d = Quantity(45, "m")
KE = (m*V**2/2).to("kJ")
F = (KE/d).to("kN")
