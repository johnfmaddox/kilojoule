**The force on a bend.** The fluid in the bend is the control volume. Its ends are pressed on by the fluid outside them, and the flow brings momentum in by one end and carries it out by the other. The force the bend's wall puts on the fluid makes up the balance, and the fluid pushes back on the bend with the opposite force:

Force on a pipe bend, along the inlet:

\begin{align}
  F_x &=   p_1  \cdot  A_1  +   \rho  \cdot  \dot{V}   \cdot  V_1  -  \left(  p_2  \cdot  A_2  +   \rho  \cdot  \dot{V}   \cdot  V_2  \right)  \cdot  \mathrm{ cos }\left( \theta \right)  
\end{align}


where $F_x$ is the force of the fluid on the bend, along the direction the flow comes in by; $p_1$ is the gage pressure where the flow comes in; $A_1$ is the area where the flow comes in; $\rho$ is the density of the fluid; $\dot{V}$ is the volume flow rate; $V_1$ is the mean velocity where the flow comes in; $p_2$ is the gage pressure where the flow leaves; $A_2$ is the area where the flow leaves; $V_2$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. Pressures are gage pressures, since the atmosphere presses on the outside of the bend all around. The bend lies in a horizontal plane, so that weight has no part. Its supports, or the bolts of its flanges, hold it with the opposite force. A nozzle or a reducer is a bend that turns the flow through no angle.

Force on a pipe bend, across the inlet:

\begin{align}
  F_y &=  -\left(  p_2  \cdot  A_2  +   \rho  \cdot  \dot{V}   \cdot  V_2  \right)  \cdot  \mathrm{ sin }\left( \theta \right) 
\end{align}


where $F_y$ is the force of the fluid on the bend, at right angles to the direction the flow comes in by, toward the side it turns to; $p_2$ is the gage pressure where the flow leaves; $A_2$ is the area where the flow leaves; $\rho$ is the density of the fluid; $\dot{V}$ is the volume flow rate; $V_2$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. It is positive toward the side the flow is turned to, and comes out negative: the fluid pushes the bend away from the turn. Pressures are gage pressures, and the bend lies in a horizontal plane.

The velocities, from the flow rate and the two areas:

\begin{align}
  A_{1} &=  \frac{  \pi  \cdot  {D_{1}}^{2}  }{ 4 } \\
    &= \frac{   3.1416   \cdot  {\left(30\ \mathrm{cm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10000\ \mathrm{cm}^{2} } \right) \notag \\
    &= 0.070686\ \mathrm{m}^{2} \notag
\end{align}

\begin{align}
  A_{2} &=  \frac{  \pi  \cdot  {D_{2}}^{2}  }{ 4 } \\
    &= \frac{   3.1416   \cdot  {\left(20\ \mathrm{cm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10000\ \mathrm{cm}^{2} } \right) \notag \\
    &= 0.031416\ \mathrm{m}^{2} \notag
\end{align}

\begin{align}
  V_{1} &=  \frac{ \dot{V} }{ A_{1} } \\
    &= \frac{ 0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 0.070686\ \mathrm{m}^{2} } \notag \\
    &= \left(2{\color{gray}{.83}}\,{\color{gray}{{\scriptstyle \pm\,0.80}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

\begin{align}
  V_{2} &=  \frac{ \dot{V} }{ A_{2} } \\
    &= \frac{ 0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 0.031416\ \mathrm{m}^{2} } \notag \\
    &= \left({\color{gray}{6.4}}\,{\color{gray}{{\scriptstyle \pm\,1.8}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

The pressure where the flow leaves, from the energy balance between the two ends at one height:

Bernoulli's equation:

\begin{align}
  p_{2} &=  p_{1} + \frac{  \rho  \cdot  \left(  {V_{1}}^{2} - {V_{2}}^{2}  \right)  }{ 2 } +   \rho  \cdot  g   \cdot  \left(  z_{1} - z_{2}  \right)  \\
    &= 150\ \mathrm{kPa} + \frac{  998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  \left(  {\left(2{\color{gray}{.83}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} - {\left({\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \right)  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1000\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}^{2}\right) } \right) + 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  \left(  0\ \mathrm{m} - 0\ \mathrm{m}  \right) \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 1000\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}^{2}\right) } \right) \notag \\
    &= \left(13{\color{gray}{3.8}}\,{\color{gray}{{\scriptstyle \pm\,9.2}}}\right)\ \mathrm{kPa} \notag
\end{align}

where $p_{2}$ is the pressure at point 2, $p_{1}$ is the pressure at point 1, $\rho$ is the density of the fluid, $V_{1}$ is the speed at point 1, $V_{2}$ is the speed at point 2, $z_1 = 0\ \mathrm{m}$ (its default), $z_2 = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $p + \rho\,V^{2}/2 + \rho\,g\,z$ stays the same along a streamline: where the flow speeds up or climbs, its pressure falls. It leaves out friction, so it suits short, smooth stretches of flow (nozzles, contractions, the flow around a body outside its boundary layer), not long pipes.

The force of the fluid on the bend:

Force on a pipe bend, along the inlet:

\begin{align}
  F_{x} &=    p_{1}  \cdot  A_{1}  +   \rho  \cdot  \dot{V}   \cdot  V_{1}  -  \left(  p_{2}  \cdot  A_{2}  +   \rho  \cdot  \dot{V}   \cdot  V_{2}  \right)  \cdot  \mathrm{ cos }\left( \theta \right)   \\
    &=  150\ \mathrm{kPa}  \cdot  0.070686\ \mathrm{m}^{2} \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{2} } \right) + 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  2{\color{gray}{.83}}\ \frac{\mathrm{m}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1000\ \mathrm{kg} \cdot \mathrm{m}/\mathrm{s}^{2} } \right) - \left(  13{\color{gray}{3.8}}\ \mathrm{kPa}  \cdot  0.031416\ \mathrm{m}^{2}  + 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  {\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{kPa} \cdot \mathrm{m} }{ 1000\ \mathrm{kg}/\mathrm{s}^{2} } \right) \right)  \cdot  \mathrm{ cos }\left( 90\ \mathrm{deg} \right) \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{2} } \right) \notag \\
    &= \left(11{\color{gray}{.17}}\,{\color{gray}{{\scriptstyle \pm\,0.32}}}\right)\ \mathrm{kN} \notag
\end{align}

where $F_{x}$ is the force of the fluid on the bend, along the direction the flow comes in by; $p_{1}$ is the gage pressure where the flow comes in; $A_{1}$ is the area where the flow comes in; $\dot{V}$ is the volume flow rate; $V_{1}$ is the mean velocity where the flow comes in; $p_{2}$ is the gage pressure where the flow leaves; $A_{2}$ is the area where the flow leaves; $V_{2}$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. Pressures are gage pressures, since the atmosphere presses on the outside of the bend all around. The bend lies in a horizontal plane, so that weight has no part. Its supports, or the bolts of its flanges, hold it with the opposite force. A nozzle or a reducer is a bend that turns the flow through no angle.

Force on a pipe bend, across the inlet:

\begin{align}
  F_{y} &=   -\left(  p_{2}  \cdot  A_{2}  +   \rho  \cdot  \dot{V}   \cdot  V_{2}  \right)  \cdot  \mathrm{ sin }\left( \theta \right)  \\
    &= -\left(  13{\color{gray}{3.8}}\ \mathrm{kPa}  \cdot  0.031416\ \mathrm{m}^{2}  + 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  {\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{kPa} \cdot \mathrm{m} }{ 1000\ \mathrm{kg}/\mathrm{s}^{2} } \right) \right)  \cdot  \mathrm{ sin }\left( 90\ \mathrm{deg} \right) \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{2} } \right) \notag \\
    &= \left(-5{\color{gray}{.47}}\,{\color{gray}{{\scriptstyle \pm\,0.43}}}\right)\ \mathrm{kN} \notag
\end{align}

where $F_{y}$ is the force of the fluid on the bend, at right angles to the direction the flow comes in by, toward the side it turns to. It is positive toward the side the flow is turned to, and comes out negative: the fluid pushes the bend away from the turn. Pressures are gage pressures, and the bend lies in a horizontal plane.

\begin{align}
  F &=  {\left({F_{x}}^{2} + {F_{y}}^{2}\right)}^{0.5} \\
    &= {\left({\left(11{\color{gray}{.17}}\ \mathrm{kN} \right)}^{2} + {\left(-5{\color{gray}{.47}}\ \mathrm{kN} \right)}^{2}\right)}^{0.5} \notag \\
    &= \left(12{\color{gray}{.44}}\,{\color{gray}{{\scriptstyle \pm\,0.48}}}\right)\ \mathrm{kN} \notag
\end{align}

The supports of the bend, or the bolts of its flanges, hold it with the opposite force.
