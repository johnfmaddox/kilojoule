\begin{align}
  \mathrm{cone} &=  \mathrm{ \underset{ compressible }{ Cone } }\left( \mathrm{air}, \mathrm{ Ma } = 2, \mathrm{ theta\_c } = 10\ \mathrm{deg} \right)  = \mathrm{ \underset{ compressible }{ Cone } }\left(  <idealgas.Properties: air, ideal gas, NASA Glenn 2002> , \mathrm{ Ma } = 2, \mathrm{ theta\_c } = 10\ \mathrm{deg} \right) =  Cone(Air, Ma=2, theta_c=10 deg) 
\end{align}

**A cone in a supersonic flow.** The shock is a cone too. Just behind it the flow has turned less than the cone's angle, and it goes on turning and slowing down to the surface, the same along every ray from the tip. That flow satisfies the Taylor-Maccoll equation, an ordinary differential equation in the ray's angle, which has no solution in closed form.

It was integrated with a Runge-Kutta method of order 5(4), with a relative tolerance of 1e-10, from a trial shock angle, where the oblique shock relations give the velocity, down to the ray on which no velocity is left across the rays: the surface. The shock angle was varied, by Brent's method, until that surface was the cone:

Shock on a cone: shock angle (Ames Research Staff, 1953):

\begin{align}
  \beta &=   \mathrm{rad}_{1}  \cdot  \mathrm{ cone\_shock\_angle }\left( Ma_{1}, \frac{ \theta_{c} }{ \mathrm{rad}_{1} }, \gamma \right)  \\
    &= 1\ \mathrm{rad}  \cdot  \mathrm{ cone\_shock\_angle }\left( 2.0, \frac{ 10\ \mathrm{deg} }{ 1\ \mathrm{rad} }, 1.4{\color{gray}{00}} \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad} } \right) \notag \\
    &= \left(31.2{\color{gray}{06}}\,{\color{gray}{{\scriptstyle \pm\,0.010}}}\right)\ \mathrm{deg} \notag
\end{align}

where $\beta$ is the angle of the shock to the flow, its half-angle; $Ma_{1}$ is the Mach number of the flow; $\theta_{c}$ is the half-angle of the cone; and $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$. The shock is a cone too, weaker than a wedge's of the same angle: the flow can pass around a cone on every side. Behind it the flow goes on turning, the same along each ray from the tip, and satisfies the Taylor-Maccoll equation, which is integrated numerically from the shock to the surface. There is no value for a cone too blunt for an attached shock.

Shock on a cone: Mach number on the surface (Ames Research Staff, 1953):

\begin{align}
  Ma_{s} &=  \mathrm{ cone\_surface\_mach }\left( Ma_{1}, \frac{ \theta_{c} }{ \mathrm{rad}_{1} }, \gamma \right) \\
    &= \mathrm{ cone\_surface\_mach }\left( 2.0, \frac{ 10\ \mathrm{deg} }{ 1\ \mathrm{rad} }, 1.4{\color{gray}{00}} \right) \notag \\
    &= 1.83{\color{gray}{40}}\,{\color{gray}{{\scriptstyle \pm\,0.0023}}} \notag
\end{align}

where $Ma_{s}$ is the Mach number on the cone's surface. Lower than the Mach number just behind the shock: the flow slows without loss between the shock and the surface, and its pressure rises. With the shock's loss of stagnation pressure it gives the pressure on the cone.

The shock itself turns the flow through less than the cone's angle:

Oblique shock: flow deflection (Ames Research Staff, 1953):

\begin{align}
  \theta &=   \mathrm{rad}_{1}  \cdot  \mathrm{ tan }^{-1}\left( \frac{  \frac{ 2 }{ \mathrm{ tan }\left( \beta \right) }  \cdot  \left(   {Ma_{1}}^{2}  \cdot  {\mathrm{ sin }\left( \beta \right)}^{2}  - 1  \right)  }{  {Ma_{1}}^{2}  \cdot  \left( \gamma + \mathrm{ cos }\left(  2  \cdot  \beta  \right) \right)  + 2 } \right)  \\
    &= 1\ \mathrm{rad}  \cdot  \mathrm{ tan }^{-1}\left( \frac{  \frac{ 2 }{ \mathrm{ tan }\left( 31.2{\color{gray}{06}}\ \mathrm{deg} \right) }  \cdot  \left(   {2.0}^{2}  \cdot  {\left(\mathrm{ sin }\left( 31.2{\color{gray}{06}}\ \mathrm{deg} \right) \right)}^{2}  - 1  \right)  }{  {2.0}^{2}  \cdot  \left( 1.4{\color{gray}{00}} + \mathrm{ cos }\left(  2  \cdot  31.2{\color{gray}{06}}\ \mathrm{deg}  \right) \right)  + 2 } \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad}^{2} } \right) \notag \\
    &= \left(1.47{\color{gray}{63}}\,{\color{gray}{{\scriptstyle \pm\,0.0034}}}\right)\ \mathrm{deg} \notag
\end{align}

where $\theta$ is the deflection of the flow, $\beta$ is the angle of the shock to the flow ahead of it, and $Ma_{1}$ is the Mach number ahead of the shock. Only the velocity normal to the shock changes: the normal Mach number $\mathrm{Ma}_1\,\sin(\beta)$ goes into the normal shock relations for the pressure, density and temperature. For a wedge of given angle solve this for $\beta$: there are two answers, of which the smaller, the weak shock, is the one seen; beyond a largest deflection the shock detaches and stands ahead of the body.

The Mach number normal to it gives the pressure just behind it, and from there to the surface the flow loses nothing:

\begin{align}
  Ma_{n1} &=   Ma_{1}  \cdot  \mathrm{ sin }\left( \beta \right)  \\
    &=  2.0  \cdot  \mathrm{ sin }\left( 31.2{\color{gray}{06}}\ \mathrm{deg} \right) \notag \\
    &= 1.036{\color{gray}{24}}\,{\color{gray}{{\scriptstyle \pm\,0.00030}}} \notag
\end{align}

Normal shock relations (Ames Research Staff, 1953), for property = pressure:

\begin{align}
  p_{\mathrm{shock},\mathrm{ratio}} &=  1 +  \frac{  2  \cdot  \gamma  }{ \gamma + 1 }  \cdot  \left(  {Ma_{n1}}^{2} - 1  \right)  \\
    &= 1 +  \frac{  2  \cdot  1.4{\color{gray}{00}}  }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left(  {1.036{\color{gray}{24}}}^{2} - 1  \right) \notag \\
    &= 1.08{\color{gray}{61}}\,{\color{gray}{{\scriptstyle \pm\,0.0011}}} \notag
\end{align}

where $p_{\mathrm{shock},\mathrm{ratio}}$ is the Mach number behind the shock, or the value behind over the value ahead; and $Ma_{n1}$ is the Mach number ahead of the shock. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.

Oblique shock: Mach number behind (Ames Research Staff, 1953) and Normal shock relations (Ames Research Staff, 1953), for property = Mach number behind:

\begin{align}
  Ma_{2} &=  \frac{ \sqrt{\frac{ {Ma_{n1}}^{2} + \frac{ 2 }{  \gamma - 1  } }{  \frac{   2  \cdot  \gamma   \cdot  {Ma_{n1}}^{2}  }{  \gamma - 1  } - 1  }} }{ \mathrm{ sin }\left(  \beta - \theta  \right) } \\
    &= \frac{ \sqrt{\frac{ {1.036{\color{gray}{24}}}^{2} + \frac{ 2 }{  1.4{\color{gray}{00}} - 1  } }{  \frac{   2  \cdot  1.4{\color{gray}{00}}   \cdot  {1.036{\color{gray}{24}}}^{2}  }{  1.4{\color{gray}{00}} - 1  } - 1  }} }{ \mathrm{ sin }\left(  31.2{\color{gray}{06}}\ \mathrm{deg} - 1.47{\color{gray}{63}}\ \mathrm{deg}  \right) } \notag \\
    &= 1.946{\color{gray}{79}}\,{\color{gray}{{\scriptstyle \pm\,0.00093}}} \notag
\end{align}

Oblique shock: Mach number behind: $Ma_{2}$ is the Mach number behind the shock. Only the velocity normal to the shock changes. Ahead of it that part's Mach number is $\mathrm{Ma}_{1}\,\sin(\beta)$, which the normal shock relations take to $\mathrm{Ma}_{n2}$; behind it the flow is at the angle $\beta - \theta$ to the shock. Behind a weak shock the flow is still supersonic, but for a narrow range near the largest deflection.

Normal shock relations: A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.

Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure and Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:

\begin{align}
  p_{\mathrm{surface},\mathrm{ratio}} &=  \frac{  p_{\mathrm{shock},\mathrm{ratio}}  \cdot  {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{2}}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }}  }{ {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{s}}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} } \\
    &= \frac{  1.08{\color{gray}{61}}  \cdot  {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {1.946{\color{gray}{79}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }}  }{ {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {1.83{\color{gray}{40}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} } \notag \\
    &= 1.29{\color{gray}{25}}\,{\color{gray}{{\scriptstyle \pm\,0.0030}}} \notag
\end{align}

Isentropic flow, stagnation to static ratios: $Ma_{2}$ is the Mach number. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.

Isentropic flow, stagnation to static ratios: $Ma_{s}$ is the Mach number. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
