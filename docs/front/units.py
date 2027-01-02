# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", quiet=True)
# %% show: units
%%kilojoule
D = Quantity(0.75, "inch")
V = Quantity(8, "ft/s")
Vdot = (V*pi*D**2/4).to("L/min")
