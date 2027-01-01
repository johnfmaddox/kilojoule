\begin{align}
  \mathrm{state} &=  \mathrm{ \underset{ compressible }{ Flow } }\left( \mathrm{air}, \mathrm{ Ma } = 2, \mathrm{ T } = 220\ \mathrm{K}, \mathrm{ p } = 30\ \mathrm{kPa} \right)  = \mathrm{ \underset{ compressible }{ Flow } }\left(  <idealgas.Properties: air, ideal gas, NASA Glenn 2002> , \mathrm{ Ma } = 2, \mathrm{ T } = 220\ \mathrm{K}, \mathrm{ p } = 30\ \mathrm{kPa} \right) =  Flow(Air, Ma=2) 
\end{align}

**A state of a gas flow.** The Mach number is the flow's speed over the speed of sound in it:

Brought to rest without heat transfer, the gas turns its kinetic energy into enthalpy: its stagnation temperature is its own plus V squared over 2 c_p, which for an ideal gas with constant specific heats depends on the Mach number alone. Without losses its entropy stays the same too, which gives the pressure and the density:

Stagnation temperature:

\begin{align}
  T_0 &= T + \frac{ {V}^{2} }{  2  \cdot  c_p  }
\end{align}


where $T$ is the static temperature, the temperature of the moving gas; $V$ is the velocity; and $c_p$ is the specific heat at constant pressure. The energy balance of a steady flow, $h + V^{2}/2$ the same before and after, with the enthalpy of an ideal gas of constant specific heat. It needs no assumption about losses: friction or a shock doesn't change it. Over the static temperature it is $1 + (\gamma - 1)/2$ $\mathrm{Ma}^{2}$.

Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = temperature:

\begin{align}
  T_{\mathrm{ratio}} &=  1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2}  \\
    &= 1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2} \notag \\
    &= 1.8{\color{gray}{02}}\,{\color{gray}{{\scriptstyle \pm\,0.028}}} \notag
\end{align}

where $T_{\mathrm{ratio}}$ is the stagnation value over static value: $T_{0}/T$, $p_{0}/p$ or $\rho_{0}/\rho$; $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$; and $Ma$ is the Mach number. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.

Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:

\begin{align}
  p_{\mathrm{ratio}} &=  {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} \\
    &= {\left(1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2} \right)}^{\frac{ 1.4{\color{gray}{01}} }{  1.4{\color{gray}{01}} - 1  }} \notag \\
    &= 7.8{\color{gray}{26}}\,{\color{gray}{{\scriptstyle \pm\,0.024}}} \notag
\end{align}

where $p_{\mathrm{ratio}}$ is the stagnation value over static value: $T_{0}/T$, $p_{0}/p$ or $\rho_{0}/\rho$. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.

\begin{align}
  T_{0} &=   T_{\mathrm{ratio}}  \cdot  T  \\
    &=  1.8{\color{gray}{02}}  \cdot  220.0\ \mathrm{K} \notag \\
    &= \left(39{\color{gray}{6.5}}\,{\color{gray}{{\scriptstyle \pm\,6.2}}}\right)\ \mathrm{K} \notag
\end{align}

\begin{align}
  p_{0} &=   p_{\mathrm{ratio}}  \cdot  p  \\
    &=  7.8{\color{gray}{26}}  \cdot  30.0\ \mathrm{kPa} \notag \\
    &= \left(234{\color{gray}{.79}}\,{\color{gray}{{\scriptstyle \pm\,0.71}}}\right)\ \mathrm{kPa} \notag
\end{align}

Speed of sound in an ideal gas (Ames Research Staff, 1953):

\begin{align}
  c &=  \sqrt{  \gamma  \cdot  R   \cdot  T } \\
    &= \sqrt{  1.4{\color{gray}{01}}  \cdot  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  220.0\ \mathrm{K} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 1\ \mathrm{J}^{0.5}/\mathrm{kg}^{0.5} } \right) \notag \\
    &= \left(29{\color{gray}{7.5}}\,{\color{gray}{{\scriptstyle \pm\,1.5}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

where $c$ is the speed of sound; $R$ is the gas constant of the gas, the universal constant over its molar mass; and $T$ is the absolute temperature. It depends on the temperature alone: 340 $\mathrm{m/s}$ in air at 15 ${}^{\circ}\mathrm{C}$. In general it is the square root of the derivative of pressure with density at constant entropy, which for a liquid is $\sqrt{K/\rho}$.

\begin{align}
  V &=   Ma  \cdot  c  \\
    &=  2.0  \cdot  29{\color{gray}{7.5}}\ \frac{\mathrm{m}}{\mathrm{s}} \notag \\
    &= \left(59{\color{gray}{4.9}}\,{\color{gray}{{\scriptstyle \pm\,3.0}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

The area the same flow would pass through, over the throat at which it would be sonic:

Area ratio of isentropic nozzle flow (Ames Research Staff, 1953):

\begin{align}
  A_{\mathrm{ratio}} &=   \frac{ 1 }{ Ma }  \cdot  {\left( \frac{ 2 }{ \gamma + 1 }  \cdot  \left( 1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2}  \right) \right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }}  \\
    &=  \frac{ 1 }{ 2.0 }  \cdot  {\left( \frac{ 2 }{ 1.4{\color{gray}{01}} + 1 }  \cdot  \left( 1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2}  \right) \right)}^{\frac{ 1.4{\color{gray}{01}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{01}} - 1  \right)  }} \notag \\
    &= 1.6{\color{gray}{87}}\,{\color{gray}{{\scriptstyle \pm\,0.011}}} \notag
\end{align}

where $A_{\mathrm{ratio}}$ is the area over the sonic throat area, $A/A^*$. The area has its minimum at Mach 1: a subsonic flow speeds up as a duct narrows, a supersonic one as it widens, so a nozzle must converge and then diverge to reach supersonic speed. Each area ratio above 1 has two Mach numbers, one on each side of 1.

A small disturbance spreads in this supersonic flow within a cone of half-angle

Mach angle (Ames Research Staff, 1953):

\begin{align}
  \mu &=   \mathrm{rad}_{1}  \cdot  \mathrm{ sin }^{-1}\left( \frac{ 1 }{ Ma } \right)  \\
    &= 1\ \mathrm{rad}  \cdot  \mathrm{ sin }^{-1}\left( \frac{ 1 }{ 2.0 } \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad}^{2} } \right) \notag \\
    &= 30.0\ \mathrm{deg} \notag
\end{align}

In the time a body moving at $V$ goes a distance $V\,t$, the sound it made at the start has spread to a distance $c\,t$, and $c$ over $V$ is 1 over the Mach number. Nothing is heard outside the cone. It is also the angle of a shock too weak to turn the flow, and of each wave of an expansion fan.
