\begin{align}
  \mathrm{wall} &=  \mathrm{ \underset{ wall.Wall }{ of\_plate } }\left( \mathrm{ U } = 20\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ x } = 1.5\ \mathrm{m}, \mathrm{ rho } = \rho, \mathrm{ mu } = \mu \right)  = \mathrm{ \underset{ wall.Wall }{ of\_plate } }\left( \mathrm{ U } = 20\ \frac{\mathrm{m}}{\mathrm{s}}, \mathrm{ x } = 1.5\ \mathrm{m}, \mathrm{ rho } = 1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}, \mathrm{ mu } = 18\ \mathrm{μPa} \cdot \mathrm{s} \right) =  Wall(tau_w=0.78042 Pa of a flat plate) 
\end{align}

**The wall's scales.** Next to a wall, a turbulent flow's velocity depends on the wall's shear stress, the density and the viscosity alone.

\begin{align}
  \nu &=  \frac{ \mu }{ \rho } \\
    &= \frac{ 18\ \mathrm{μPa} \cdot \mathrm{s} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 10^{6}\ \mathrm{m} \cdot \mathrm{μPa} \cdot \mathrm{s}^{2} } \right) \notag \\
    &= \left(1.5{\color{gray}{00}}\,{\color{gray}{{\scriptstyle \pm\,0.071}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \notag
\end{align}

The shear stress on a flat plate, from the local friction coefficient of its turbulent boundary layer:

\begin{align}
  Re_{x} &=  \frac{  U  \cdot  x  }{ \nu } \\
    &= \frac{  20\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  1.5\ \mathrm{m}  }{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \notag \\
    &= \left(2{\color{gray}{.00}}\,{\color{gray}{{\scriptstyle \pm\,0.12}}}\right)\times 10^{6} \notag
\end{align}

Flat plate, turbulent, local friction coefficient (Schlichting and Gersten, 2000):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  C_{f} &=   0.0592  \cdot  {Re_{x}}^{\frac{ -1 }{ 5 }}  \\
    &=  0.0592  \cdot  {\left(2{\color{gray}{.00}}\times 10^{6} \right)}^{\frac{ -1 }{ 5 }} \notag \\
    &= 0.003{\color{#CC5F14}{2}}{\color{gray}{52}}\,{\color{gray}{{\scriptstyle \pm\,0.000039}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.00049_{\mathrm{corr}}}}} \notag
\end{align}

where $C_{f}$ is the local friction coefficient and $Re_{x}$ is the local Reynolds number. Properties at the film temperature, $T_{f} = (T_{s} + T_{\infty})/2$. $x$ is measured from the leading edge; the wall shear stress is $\tau_{s} = C_{f,x}\,\rho\,u_{\infty}^{2}/2$.

\begin{align}
  \tau_{w} &=  \frac{   C_{f}  \cdot  \rho   \cdot  {U}^{2}  }{ 2 } \\
    &= \frac{   0.003{\color{#CC5F14}{2}}{\color{gray}{52}}  \cdot  1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}   \cdot  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{ 2 } \cdot \left( \frac{ 1\ \mathrm{Pa} }{ 1\ \mathrm{kg}/\left(\mathrm{m} \cdot \mathrm{s}^{2}\right) } \right) \notag \\
    &= \left(0{\color{#CC5F14}{.7}}{\color{gray}{80}}\,{\color{gray}{{\scriptstyle \pm\,0.030}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.12_{\mathrm{corr}}}}}\right)\ \mathrm{Pa} \notag
\end{align}

The shear stress as a velocity is the friction velocity, and the kinematic viscosity over it is the viscous length, which distances from the wall are counted in:

Friction velocity:

\begin{align}
  u_{\tau} &=  \sqrt{\frac{ \tau_{w} }{ \rho }} \\
    &= \sqrt{\frac{ 0{\color{#CC5F14}{.7}}{\color{gray}{80}}\ \mathrm{Pa} }{ 1.2\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} } \right)} \notag \\
    &= \left(0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\,{\color{gray}{{\scriptstyle \pm\,0.0049}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.061_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

where $\tau_{w}$ is the shear stress on the wall and $\rho$ is the density of the fluid. It is a few percent of the stream's velocity. With the kinematic viscosity it makes the viscous length, $\nu/u_\tau$, the scale of distances from the wall.

\begin{align}
  \delta_{\nu} &=  \frac{ \nu }{ u_{\tau} } \\
    &= \frac{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} }{ 0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}} } \cdot \left( \frac{ 10^{6}\ \mathrm{μm} }{ 1\ \mathrm{m} } \right) \notag \\
    &= \left(1{\color{#CC5F14}{8}}{\color{gray}{.60}}\,{\color{gray}{{\scriptstyle \pm\,0.79}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,1.4_{\mathrm{corr}}}}}\right)\ \mathrm{μm} \notag
\end{align}

The viscous sublayer reaches to 5 of those lengths, and the logarithmic layer starts at about 30. A mesh that resolves the wall has its first cell center at about 1:

\begin{align}
  y_{1} &=  \delta_{\nu}  = 1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) = \left(0.01{\color{#CC5F14}{8}}{\color{gray}{60}}\,{\color{gray}{{\scriptstyle \pm\,0.00079}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0014_{\mathrm{corr}}}}}\right)\ \mathrm{mm}
\end{align}

\begin{align}
  y_{5} &=   5  \cdot  \delta_{\nu}  \\
    &= 5  \cdot  1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) \notag \\
    &= \left(0.09{\color{gray}{30}}\,{\color{gray}{{\scriptstyle \pm\,0.0040}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.0070_{\mathrm{corr}}}}}\right)\ \mathrm{mm} \notag
\end{align}

\begin{align}
  y_{30} &=   30  \cdot  \delta_{\nu}  \\
    &= 30  \cdot  1{\color{#CC5F14}{8}}{\color{gray}{.60}}\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) \notag \\
    &= \left(0.5{\color{gray}{58}}\,{\color{gray}{{\scriptstyle \pm\,0.024}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.042_{\mathrm{corr}}}}}\right)\ \mathrm{mm} \notag
\end{align}

**The velocity at a distance.** The distance in wall units:

Distance from a wall in wall units:

\begin{align}
  y_{\mathrm{plus}} &=  \frac{  y  \cdot  u_{\tau}  }{ \nu } \\
    &= \frac{  2\ \mathrm{mm}  \cdot  0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}}  }{ 1.5{\color{gray}{00}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} } \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \notag \\
    &= 10{\color{gray}{7.5}}\,{\color{gray}{{\scriptstyle \pm\,4.6}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,8.1_{\mathrm{corr}}}}} \notag
\end{align}

where $y_{\mathrm{plus}}$ is the distance from the wall in wall units, $y$ is the distance from the wall, and $\nu$ is the kinematic viscosity. The viscous sublayer reaches to about 5, and the logarithmic layer starts at about 30. A mesh that resolves the wall has its first cell center at about 1; one that uses a wall function has it at 30 or more.

It is in the logarithmic layer, where the turbulent stresses carry the wall's shear stress:

Logarithmic law of the wall (White, 2006):<sup data-kilojoule-note="2">‡</sup>

\begin{align}
  u_{\mathrm{plus}} &=  \frac{ \mathrm{ ln }\left( y_{\mathrm{plus}} \right) }{ \kappa } + B \\
    &= \frac{ \mathrm{ ln }\left( 10{\color{gray}{7.5}} \right) }{ 0.41 } + 5.0 \notag \\
    &= 16{\color{gray}{.41}}\,{\color{gray}{{\scriptstyle \pm\,0.10}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,0.18_{\mathrm{corr}}}}} \notag
\end{align}

where $u_{\mathrm{plus}}$ is the velocity over the friction velocity. It holds from about 30 wall units out to a fifth or so of the boundary layer's thickness or the pipe's radius, and is the basis of the wall functions of turbulence models. The constants are fitted to measurements and differ a little between authors.

\begin{align}
  u &=   u_{\mathrm{plus}}  \cdot  u_{\tau}  \\
    &=  16{\color{gray}{.41}}  \cdot  0.8{\color{#CC5F14}{0}}{\color{gray}{64}}\ \frac{\mathrm{m}}{\mathrm{s}} \notag \\
    &= \left(1{\color{#CC5F14}{3.2}}{\color{gray}{33}}\,{\color{gray}{{\scriptstyle \pm\,0.062}}}\,{\color{#CC5F14}{{\scriptstyle \pm\,1.1_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

Spalding's formula, which `Wall.u` uses in every layer, gives 13.119 m/s.

<hr data-kilojoule-notes width="25%" align="left">

<small data-kilojoule-note="1"><sup>†</sup> Uncertainty of Flat plate, turbulent, local friction coefficient: ±15 % (Schlichting and Gersten, 2000).</small><br>
<small data-kilojoule-note="2"><sup>‡</sup> No published uncertainty was found for Logarithmic law of the wall.</small>
