**Sizing a pipe.** The head a pipe loses depends on its diameter through the velocity, the Reynolds number and the relative roughness at once:

Head loss of a pipe with fittings:

\begin{align}
  h_L &= \frac{  \left( \frac{  f  \cdot  L  }{ D } + \Sigma K_L \right)  \cdot  {V}^{2}  }{  2  \cdot  g  }
\end{align}


where $h_L$ is the head loss, $f$ is the Darcy friction factor, $L$ is the length of the pipe, $D$ is the pipe diameter, $\Sigma K_L$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g$ is the gravitational acceleration. A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\,g\,h_L$.

Friction factor for all regimes (Churchill) (Churchill, 1977b):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  f &=  8  \cdot  {\left({\left(\frac{ 8 }{ \mathrm{Re}_D }\right)}^{12} + {\left(A + B\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} 
\end{align}


where $f$ is the Darcy friction factor, $\mathrm{Re}_D$ is the Reynolds number, $A$ is Churchill's turbulent term, $B$ is Churchill's transition term, $A = {\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ \mathrm{Re}_D }\right)}^{0.9} +  0.27  \cdot  \varepsilon/D  } \right) \right)}^{16}$, and $B = {\left(\frac{ 37530 }{ \mathrm{Re}_D }\right)}^{16}$. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.

so the diameter that loses a given head has no closed form. For a pipe without fittings, Swamee and Jain's explicit formula is within a few percent of it:

\begin{align}
  \nu &=  \frac{ \mu }{ \rho } \\
    &= \frac{ 1.0\ \mathrm{mPa} \cdot \mathrm{s} }{ 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1000\ \mathrm{m} \cdot \mathrm{mPa} \cdot \mathrm{s}^{2} } \right) \notag \\
    &= \left(1.0{\color{gray}{02}}\,{\color{gray}{{\scriptstyle \pm\,0.057}}}\right)\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \notag
\end{align}

Pipe diameter for a flow rate and head loss (Swamee–Jain) (Swamee and Jain, 1976):<sup data-kilojoule-note="2">‡</sup>

\begin{align}
  D_{\mathrm{estimate}} &=   0.66  \cdot  {\left( {\epsilon}^{1.25}  \cdot  {\left(\frac{  L  \cdot  {\dot{V}}^{2}  }{  g  \cdot  h_{L}  }\right)}^{4.75}  +   \nu  \cdot  {\dot{V}}^{9.4}   \cdot  {\left(\frac{ L }{  g  \cdot  h_{L}  }\right)}^{5.2} \right)}^{0.04}  \\
    &= 0.66  \cdot  {\left( {\left(0.045\ \mathrm{mm} \right)}^{1.25}  \cdot  {\left(\frac{  120\ \mathrm{m}  \cdot  {\left(18\ \frac{\mathrm{l}}{\mathrm{s}} \right)}^{2}  }{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  5\ \mathrm{m}  }\right)}^{4.75}  + 1.0{\color{gray}{02}}\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  \cdot  {\left(18\ \frac{\mathrm{l}}{\mathrm{s}} \right)}^{9.4}   \cdot  {\left(\frac{ 120\ \mathrm{m} }{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  5\ \mathrm{m}  }\right)}^{5.2} \cdot \left( \frac{ 11220.18\ \mathrm{l}^{0.09999999999999964} \cdot \mathrm{mm}^{1.25} }{ 1\ \mathrm{m}^{1.5499999999999998} } \right)\right)}^{0.04} \cdot \left( \frac{ 51.28614\ \mathrm{m}^{0.19} \cdot \mathrm{mm}^{0.95} }{ 1\ \mathrm{l}^{0.38} } \right) \notag \\
    &= \left(10{\color{#CC5F14}{5.0}}{\color{gray}{29}}\,{\color{gray}{{\scriptstyle \pm\,0.099}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,3.2_{\mathrm{corr}}}}}\right)\ \mathrm{mm} \notag
\end{align}

where $D_{\mathrm{estimate}}$ is the pipe diameter, $\epsilon$ is the roughness height, $L$ is the length of the pipe, $\dot{V}$ is the volume flow rate, $h_{L}$ is the head loss, $\nu$ is the kinematic viscosity, and $g = 9.80665 m/s²$ (its default). For turbulent flow, at Reynolds numbers from 5000 to 3e8, and a pipe without fittings. It is a fit to the Colebrook equation, within 3 % of its diameter over that range.

The diameter itself was found by Brent's method, so that the head loss is the one given:

| Result | |
| --- | --- |
| diameter | 103.42 mm |

With it, the head loss comes back:

\begin{align}
  V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
    &= \frac{ 18\ \frac{\mathrm{l}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(10{\color{#CC5F14}{3}}{\color{gray}{.42}}\ \mathrm{mm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 1000\ \mathrm{m} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{l} } \right) \notag \\
    &= \left(2{\color{#CC5F14}{.14}}{\color{gray}{27}}\,{\color{gray}{{\scriptstyle \pm\,0.0046}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.13_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

\begin{align}
  Re_{D} &=  \frac{   \rho  \cdot  V   \cdot  D  }{ \mu } \\
    &= \frac{ 998\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  2{\color{#CC5F14}{.14}}{\color{gray}{27}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  10{\color{#CC5F14}{3}}{\color{gray}{.42}}\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{mPa} \cdot \mathrm{s} }{ 1\ \mathrm{kg} \cdot \mathrm{mm}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 1.0\ \mathrm{mPa} \cdot \mathrm{s} } \notag \\
    &= \left(2{\color{gray}{.21}}\,{\color{gray}{{\scriptstyle \pm\,0.13}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.066_{\mathrm{corr}}}}}\right)\times 10^{5} \notag
\end{align}

Friction factor for all regimes (Churchill) (Churchill, 1977b):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  f &=   8  \cdot  {\left({\left(\frac{ 8 }{ Re_{D} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ Re_{D} }\right)}^{0.9} +  0.27  \cdot  \frac{ \epsilon }{ D }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ Re_{D} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }}  \\
    &=  8  \cdot  {\left({\left(\frac{ 8 }{ 2{\color{gray}{.21}}\times 10^{5} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ 2{\color{gray}{.21}}\times 10^{5} }\right)}^{0.9} +  0.27  \cdot  \frac{ 0.045\ \mathrm{mm} }{ 10{\color{#CC5F14}{3}}{\color{gray}{.42}}\ \mathrm{mm} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ 2{\color{gray}{.21}}\times 10^{5} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \notag \\
    &= 0.01{\color{#CC5F14}{8}}{\color{gray}{41}}\,{\color{gray}{{\scriptstyle \pm\,0.00010}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0027_{\mathrm{corr}}}}} \notag
\end{align}

where $f$ is the Darcy friction factor and $Re_{D}$ is the Reynolds number. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.

Head loss of a pipe with fittings:

\begin{align}
  h_{\mathrm{check}} &=  \frac{  \left( \frac{  f  \cdot  L  }{ D } + K_{\mathrm{sum}} \right)  \cdot  {V}^{2}  }{  2  \cdot  g  } \\
    &= \frac{  \left( \frac{  0.01{\color{#CC5F14}{8}}{\color{gray}{41}}  \cdot  120\ \mathrm{m}  }{ 10{\color{#CC5F14}{3}}{\color{gray}{.42}}\ \mathrm{mm} } + 0.0 \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \right)  \cdot  {\left(2{\color{#CC5F14}{.14}}{\color{gray}{27}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \notag \\
    &= \left(5.00{\color{#CC5F14}{00}}{\color{gray}{00}}\,{\color{gray}{{\scriptstyle \pm\,0.000069}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0042_{\mathrm{corr}}}}}\right)\ \mathrm{m} \notag
\end{align}

where $h_{\mathrm{check}}$ is the head loss, $D$ is the pipe diameter, $K_{\mathrm{sum}}$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g = 9.80665 m/s²$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\,g\,h_L$.

<hr data-kilojoule-notes width="25%" align="left">

<small data-kilojoule-note="1"><sup>†</sup> Uncertainty of Friction factor for all regimes (Churchill): ±15 % (White, 2016, Sec. 6.6).</small><br>
<small data-kilojoule-note="2"><sup>‡</sup> Uncertainty of Pipe diameter for a flow rate and head loss (Swamee–Jain): ±3 % (White, 2016, Sec. 6.6).</small>
