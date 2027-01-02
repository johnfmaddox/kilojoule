\begin{align}
  \mathrm{pipe} &=  \mathrm{ \underset{ pipes }{ Pipe } }\left( \mathrm{ L } = 120\ \mathrm{m}, \mathrm{ D } = 10\ \mathrm{cm}, \mathrm{ roughness } = 0.045\ \mathrm{mm}, \mathrm{ K } = 4.5 \right)  =  Pipe(L=120 m, D=10 cm)  
\end{align}

\begin{align}
  \mathrm{line} &=  \mathrm{ \underset{ pipes }{ System } }\left( \mathrm{pipe}, \mathrm{ rho } = \rho, \mathrm{ mu } = \mu, \mathrm{ static\_head } = 12\ \mathrm{m} \right)  = \mathrm{ \underset{ pipes }{ System } }\left(  Pipe(L=120 m, D=10 cm) , \mathrm{ rho } = 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}, \mathrm{ mu } = 1.0\ \mathrm{mPa} \cdot \mathrm{s}, \mathrm{ static\_head } = 12\ \mathrm{m} \right) =  System(1 pipe, not solved) 
\end{align}

**A pipe system.** Between the surface the liquid is taken from and the one it is delivered to, the mechanical energy balance gives the head the flow takes, the system's head: the static head, and the head lost on the way.

System head of a pipe line:

\begin{align}
  h_{sys} &=  z_{2} - z_{1}  + \frac{  p_{2} - p_{1}  }{  \rho  \cdot  g  } + h_L
\end{align}


where $h_{sys}$ is the system head, $z_{2}$ is the height of the surface it is delivered to, $z_{1}$ is the height of the surface the liquid is taken from, $p_{2}$ is the pressure on the surface it is delivered to, $p_{1}$ is the pressure on the surface it is taken from, $\rho$ is the density of the fluid, $g$ is the gravitational acceleration, and $h_L$ is the head lost in the pipes and fittings. It is the mechanical energy balance between two free surfaces, where the velocities are small. Plotted against the flow rate it is the system curve: it starts at the static head and rises nearly as the flow rate squared, as the head lost does.

The head a pipe loses is its friction and its fittings' losses, with the friction factor from the Reynolds number and the relative roughness:

Head loss of a pipe with fittings:

\begin{align}
  h_L &= \frac{  \left( \frac{  f  \cdot  L  }{ D } + \Sigma K_L \right)  \cdot  {V}^{2}  }{  2  \cdot  g  }
\end{align}


where $h_L$ is the head loss, $f$ is the Darcy friction factor, $L$ is the length of the pipe, $D$ is the pipe diameter, $\Sigma K_L$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g$ is the gravitational acceleration. A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\,g\,h_L$.

A pump runs where the head it gives is the head the system takes:

Operating point of a pump:

\begin{align}
  h_{pump} &= h_{sys}
\end{align}


where $h_{pump}$ is the head the pump gives at the flow rate and $h_{sys}$ is the head the system takes at the flow rate. The pump's head falls with the flow rate and the system's rises, so the two curves cross at one point. A pump does best with that point near its best efficiency. Closing a valve steepens the system's curve and moves the point to less flow; changing the pump's speed moves the pump's curve.

Both heads depend on the flow rate, and the friction factor with them, so the flow rate has no closed form. It was found by Brent's method, which closes in on the flow rate where the pump's head less the system's is zero:

| Result | |
| --- | --- |
| flow rate | 23.289 L/s |

At that flow rate, pipe by pipe:

\begin{align}
  V_{1} &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D_{1}}^{2}  }{ 4 } } \\
    &= \frac{ 23{\color{#CC5F14}{.2}}{\color{gray}{89}}\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(10\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{L} } \right) \notag \\
    &= \left(2.9{\color{#CC5F14}{6}}{\color{gray}{52}}\,{\color{gray}{{\scriptstyle \pm\,0.0024}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.078_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

\begin{align}
  Re_{1} &=  \frac{   \rho  \cdot  V_{1}   \cdot  D_{1}  }{ \mu } \\
    &= \frac{ 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  2.9{\color{#CC5F14}{6}}{\color{gray}{52}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  10\ \mathrm{cm} \cdot \left( \frac{ 10\ \mathrm{mPa} \cdot \mathrm{s} }{ 1\ \mathrm{cm} \cdot \mathrm{kg}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 1.0\ \mathrm{mPa} \cdot \mathrm{s} } \notag \\
    &= \left(2{\color{gray}{.96}}\,{\color{gray}{{\scriptstyle \pm\,0.17}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.078_{\mathrm{corr}}}}}\right)\times 10^{5} \notag
\end{align}

Friction factor for all regimes (Churchill, 1977b):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  f_{1} &=   8  \cdot  {\left({\left(\frac{ 8 }{ Re_{1} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ Re_{1} }\right)}^{0.9} +  0.27  \cdot  \frac{ \epsilon_{1} }{ D_{1} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ Re_{1} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }}  \\
    &=  8  \cdot  {\left({\left(\frac{ 8 }{ 2{\color{gray}{.96}}\times 10^{5} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ 2{\color{gray}{.96}}\times 10^{5} }\right)}^{0.9} +  0.27  \cdot  \frac{ 0.045\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{cm} }{ 10\ \mathrm{mm} } \right) }{ 10\ \mathrm{cm} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ 2{\color{gray}{.96}}\times 10^{5} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \notag \\
    &= 0.01{\color{#CC5F14}{80}}{\color{gray}{53}}\,{\color{gray}{{\scriptstyle \pm\,0.000086}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0027_{\mathrm{corr}}}}} \notag
\end{align}

where $f_{1}$ is the Darcy friction factor and $Re_{1}$ is the Reynolds number. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.

Head loss of a pipe with fittings:

\begin{align}
  h_{1} &=  \frac{  \left( \frac{  f_{1}  \cdot  L_{1}  }{ D_{1} } + K_{1} \right)  \cdot  {V_{1}}^{2}  }{  2  \cdot  g  } \\
    &= \frac{  \left( \frac{  0.01{\color{#CC5F14}{80}}{\color{gray}{53}}  \cdot  120\ \mathrm{m}  }{ 10\ \mathrm{cm} } + 4.5 \cdot \left( \frac{ 1\ \mathrm{m} }{ 100\ \mathrm{cm} } \right) \right)  \cdot  {\left(2.9{\color{#CC5F14}{6}}{\color{gray}{52}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 100\ \mathrm{cm} }{ 1\ \mathrm{m} } \right) \notag \\
    &= \left(11{\color{#CC5F14}{.7}}{\color{gray}{29}}\,{\color{gray}{{\scriptstyle \pm\,0.027}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.86_{\mathrm{corr}}}}}\right)\ \mathrm{m} \notag
\end{align}

where $h_{1}$ is the head loss, $L_{1}$ is the length of the pipe, $D_{1}$ is the pipe diameter, $K_{1}$ is the sum of the fittings' loss coefficients, $V_{1}$ is the mean velocity in the pipe, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\,g\,h_L$.

\begin{align}
  h_{L} &=  h_{1}  = \left(11{\color{#CC5F14}{.7}}{\color{gray}{29}}\,{\color{gray}{{\scriptstyle \pm\,0.027}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.86_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
\end{align}

System head of a pipe line:

\begin{align}
  h_{\mathrm{sys}} &=   z_{2} - z_{1}  + \frac{  p_{2} - p_{1}  }{  \rho  \cdot  g  } + h_{L} \\
    &=  12\ \mathrm{m} - 0\ \mathrm{m}  + \frac{  1.0133\times 10^{5}\ \mathrm{Pa} - 1.0133\times 10^{5}\ \mathrm{Pa}  }{  998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} } \right) + 11{\color{#CC5F14}{.7}}{\color{gray}{29}}\ \mathrm{m} \notag \\
    &= \left(23{\color{#CC5F14}{.7}}{\color{gray}{29}}\,{\color{gray}{{\scriptstyle \pm\,0.027}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.86_{\mathrm{corr}}}}}\right)\ \mathrm{m} \notag
\end{align}

where $h_{\mathrm{sys}}$ is the system head, $z_{2}$ is the height of the surface it is delivered to, $\rho$ is the density of the fluid, $h_{L}$ is the head lost in the pipes and fittings, $z_{1} = 0\ \mathrm{m}$ (its default), $p_{1} = 101325\ \mathrm{Pa}$ (its default), $p_{2} = 101325\ \mathrm{Pa}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It is the mechanical energy balance between two free surfaces, where the velocities are small. Plotted against the flow rate it is the system curve: it starts at the static head and rises nearly as the flow rate squared, as the head lost does.

The pump's head at that flow rate is the same. It is from the parabola fitted by least squares through the points of its curve:

| Result | |
| --- | --- |
| pump head | 23.729 m |

The power to the pump's shaft, with its efficiency at that flow rate, from its curve:

Pump power from its head:

\begin{align}
  \dot{W} &=  \frac{    \rho  \cdot  g   \cdot  \dot{V}   \cdot  h_{\mathrm{sys}}  }{ \eta } \\
    &= \frac{    998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  23{\color{#CC5F14}{.2}}{\color{gray}{89}}\ \frac{\mathrm{L}}{\mathrm{s}}   \cdot  23{\color{#CC5F14}{.7}}{\color{gray}{29}}\ \mathrm{m}  }{ 0.77{\color{#CC5F14}{5}}{\color{gray}{93}} } \cdot \left( \frac{ 1\ \mathrm{kW} \cdot \mathrm{m} \cdot \mathrm{s}^{3} }{ 10^{6}\ \mathrm{kg} \cdot \mathrm{L} } \right) \notag \\
    &= \left(6.97{\color{#CC5F14}{0}}{\color{gray}{32}}\,{\color{gray}{{\scriptstyle \pm\,0.00018}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0081_{\mathrm{corr}}}}}\right)\ \mathrm{kW} \notag
\end{align}

where $\dot{W}$ is the power to the pump's shaft, $\dot{V}$ is the volume flow rate, $h_{\mathrm{sys}}$ is the head supplied by the pump, $\eta$ is the efficiency of the pump, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $\rho\,g\,\dot{V}\,h$ is the power given to the fluid. For a turbine the shaft gets $\eta$ times that.

<hr data-kilojoule-notes width="25%" align="left">

<small data-kilojoule-note="1"><sup>†</sup> Uncertainty of Friction factor for all regimes (Churchill): ±15 % (White, 2016, Sec. 6.6).</small>
