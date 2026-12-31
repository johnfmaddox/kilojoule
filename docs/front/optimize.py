# %% hide
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC", quiet=True)
%config InlineBackend.figure_formats = ['png']
price_ins = Quantity(400, "USD/m^3")     # insulation, installed
price_heat = Quantity(0.060, "USD/kWh")  # heat lost, over its life
k_ins = Quantity(0.040, "W/m/K")
Delta_T = Quantity(40, "delta_degC")
t_life = Quantity(10, "yr")
# %% show: optimize
%%kilojoule
L_ins = kj.Design("mm", bounds=(20, 300))
cost = (price_ins*L_ins + price_heat*t_life*k_ins*Delta_T/L_ins).to("USD/m^2")
kj.minimize(cost)   #[plot]
