# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
air = kj.realfluid.Properties("air")
D = Quantity(25, "mm")
V = Quantity(6, "m/s")
T_f = Quantity(60, "degC")
p_atm = Quantity(1, "atm")
# %% show: search-formulas
kj.formulas.search("Nusselt").where(flow="external", geometry="circular cylinder")
# %% show: formulas
%%kilojoule
Re_D = (V*D/air.nu(T=T_f, p=p_atm)).to("")
Pr = air.Pr(T=T_f, p=p_atm)
Nu_D = kj.formulas.churchill_bernstein(Re_D=Re_D, Pr=Pr)
# %% show: sources
kj.Sources()
