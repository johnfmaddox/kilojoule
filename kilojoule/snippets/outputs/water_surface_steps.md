\begin{align}
  \mathrm{canal} &=  \mathrm{ \underset{ channels }{ Channel } }\left( \mathrm{ \underset{ channels }{ Trapezoid } }\left( \mathrm{ b } = 6\ \mathrm{m}, \mathrm{ z } = 2 \right), \mathrm{ Q } = 11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}, \mathrm{ n } = 0.025, \mathrm{ slope } = 0.0016 \right)  =  Channel(Trapezoid(b=6 m, z=2), Q=11 m³/s, n=0.025, slope=0.0016)  
\end{align}

**Gradually varied flow.** Where the depth changes slowly along a channel, the pressure is hydrostatic and friction acts as it would in uniform flow at the local depth. The energy balance then gives the slope of the water surface:

Gradually varied flow (Chow, 1959):

\begin{align}
  \frac{dy}{dx} &= \frac{  S_0 - S_f  }{  1 - {\mathrm{Fr}}^{2}  }
\end{align}


where $\frac{dy}{dx}$ is the rate of change of the depth along the channel, positive where it deepens downstream; $S_0$ is the slope of the channel bed, the drop per length; $S_f$ is the friction slope at the depth; and $\mathrm{Fr}$ is the Froude number at the depth, on the hydraulic depth. The depth is steady where the bed's slope is the friction slope, at the normal depth, and changes without limit where the Froude number is 1, at the critical depth. Those two depths divide the flow into three zones, and a surface stays in the zone it starts in: above both depths (zone 1), between them (zone 2), or below both (zone 3). The slope is mild $(M)$ where the normal depth is the higher, and steep $(S)$ where the critical depth is.

Friction slope (Manning) (Chow, 1959):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  S_f &= {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A   \cdot  {R_h}^{\frac{ 2 }{ 3 }}  }\right)}^{2}
\end{align}


where $S_f$ is the friction slope, $n$ is Manning's roughness coefficient, $\dot{V}$ is the volume flow rate, $A$ is the cross-sectional area of the flow, and $R_h$ is the hydraulic radius. It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow.

**The profile.** The depth given, 1.6 m, is above the normal depth, which is above the critical depth: an M1 profile, the backwater behind a dam or a weir on a mild slope. The flow is subcritical, and the depth falls toward the normal depth upstream.

**How it was found.** The distance between two depths is the integral of dx/dy between them, which was evaluated by adaptive quadrature, from each of the profile's points to the next. By hand, the direct step method does the same in a few steps: across a step the specific energy changes by the bed's fall less friction's, with the friction slope taken as the mean of the two ends':

Direct step method (Chow, 1959):

\begin{align}
  \Delta x &= \frac{  E_2 - E_1  }{  S_0 - \bar{S}_f  }
\end{align}


where $\Delta x$ is the length of the reach, positive downstream from section 1 to section 2; $E_2$ is the specific energy at the second depth; $E_1$ is the specific energy at the first depth; $S_0$ is the slope of the channel bed, the drop per length; and $\bar{S}_f$ is the mean of the friction slopes at the two depths. It is the energy balance across a short reach, with the friction slope taken as the mean of the two ends'. Divide the range of depths into steps, work each, and add the lengths; more steps follow the curve of the surface more closely. A negative length is upstream.

The first of 8 steps, in full:

Flow area of a channel section, for section = trapezoid:

\begin{align}
  A_{1} &=   \left( b +  z  \cdot  y_{1}  \right)  \cdot  y_{1}  \\
    &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.6\ \mathrm{m}  \right)  \cdot  1.6\ \mathrm{m} \notag \\
    &= \left(14{\color{gray}{.72}}\,{\color{gray}{{\scriptstyle \pm\,0.70}}}\right)\ \mathrm{m}^{2} \notag
\end{align}

where $A_{1}$ is the cross-sectional area of the flow, $b$ is the width of the bed, $z$ is the side slope: how far a side goes out for a unit it rises, and $y_{1}$ is the depth of the flow. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$: the trapezoid's equation gives theirs.

Wetted perimeter of a channel section, for section = trapezoid:

\begin{align}
  P_{1} &=  b +   2  \cdot  y_{1}   \cdot  \sqrt{1 + {z}^{2}}  \\
    &= 6\ \mathrm{m} +   2  \cdot  1.6\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \notag \\
    &= \left(13{\color{gray}{.16}}\,{\color{gray}{{\scriptstyle \pm\,0.25}}}\right)\ \mathrm{m} \notag
\end{align}

where $P_{1}$ is the wetted perimeter. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.

Hydraulic radius:

\begin{align}
  R_{1} &=  \frac{ A_{1} }{ P_{1} } \\
    &= \frac{ 14{\color{gray}{.72}}\ \mathrm{m}^{2} }{ 13{\color{gray}{.16}}\ \mathrm{m} } \notag \\
    &= \left(1.1{\color{gray}{19}}\,{\color{gray}{{\scriptstyle \pm\,0.032}}}\right)\ \mathrm{m} \notag
\end{align}

A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\,y/(b + 2\,y)$.

Specific energy in a channel of any section:

\begin{align}
  E_{1} &=  y_{1} + \frac{ {\dot{V}}^{2} }{   2  \cdot  g   \cdot  {A_{1}}^{2}  } \\
    &= 1.6\ \mathrm{m} + \frac{ {\left(11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(14{\color{gray}{.72}}\ \mathrm{m}^{2} \right)}^{2}  } \notag \\
    &= \left(1.6{\color{gray}{28}}\,{\color{gray}{{\scriptstyle \pm\,0.054}}}\right)\ \mathrm{m} \notag
\end{align}

where $E_{1}$ is the specific energy, $\dot{V}$ is the volume flow rate, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Two depths have each specific energy above the least: a deep slow one and a shallow fast one, the alternate depths. A flow that loses no head, under a gate or over a smooth step, passes from one to the other.

Friction slope (Manning) (Chow, 1959):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  S_{f1} &=  {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A_{1}   \cdot  {R_{1}}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
    &= {\left(\frac{  0.025  \cdot  11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}  }{   1.0\ \frac{\mathrm{m}^{1/3}}{\mathrm{s}}  \cdot  14{\color{gray}{.72}}\ \mathrm{m}^{2}   \cdot  {\left(1.1{\color{gray}{19}}\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \notag \\
    &= 0.0003{\color{gray}{00}}\,{\color{gray}{{\scriptstyle \pm\,0.000040}}} \notag
\end{align}

where $S_{f1}$ is the friction slope and $n$ is Manning's roughness coefficient. It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow.

Flow area of a channel section, for section = trapezoid:

\begin{align}
  A_{2} &=   \left( b +  z  \cdot  y_{2}  \right)  \cdot  y_{2}  \\
    &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.5375\ \mathrm{m}  \right)  \cdot  1.5375\ \mathrm{m} \notag \\
    &= 13.953\ \mathrm{m}^{2} \notag
\end{align}

where $A_{2}$ is the cross-sectional area of the flow and $y_{2}$ is the depth of the flow. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$: the trapezoid's equation gives theirs.

Wetted perimeter of a channel section, for section = trapezoid:

\begin{align}
  P_{2} &=  b +   2  \cdot  y_{2}   \cdot  \sqrt{1 + {z}^{2}}  \\
    &= 6\ \mathrm{m} +   2  \cdot  1.5375\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \notag \\
    &= 12.876\ \mathrm{m} \notag
\end{align}

where $P_{2}$ is the wetted perimeter. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.

Hydraulic radius:

\begin{align}
  R_{2} &=  \frac{ A_{2} }{ P_{2} } \\
    &= \frac{ 13.953\ \mathrm{m}^{2} }{ 12.876\ \mathrm{m} } \notag \\
    &= 1.0836\ \mathrm{m} \notag
\end{align}

A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\,y/(b + 2\,y)$.

Specific energy in a channel of any section:

\begin{align}
  E_{2} &=  y_{2} + \frac{ {\dot{V}}^{2} }{   2  \cdot  g   \cdot  {A_{2}}^{2}  } \\
    &= 1.5375\ \mathrm{m} + \frac{ {\left(11\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \right)}^{2} }{   2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  {\left(13.953\ \mathrm{m}^{2} \right)}^{2}  } \notag \\
    &= 1.5692\ \mathrm{m} \notag
\end{align}

where $E_{2}$ is the specific energy and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). Two depths have each specific energy above the least: a deep slow one and a shallow fast one, the alternate depths. A flow that loses no head, under a gate or over a smooth step, passes from one to the other.

Friction slope (Manning) (Chow, 1959):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  S_{f2} &=  {\left(\frac{  n  \cdot  \dot{V}  }{   k_{n}  \cdot  A_{2}   \cdot  {R_{2}}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \\
    &= {\left(\frac{  0.025  \cdot  11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}  }{   1.0\ \frac{\mathrm{m}^{1/3}}{\mathrm{s}}  \cdot  13.953\ \mathrm{m}^{2}   \cdot  {\left(1.0836\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}  }\right)}^{2} \notag \\
    &= 0.000349 \notag
\end{align}

where $S_{f2}$ is the friction slope. It is the slope a uniform flow at this depth and flow rate would need. Where the depth changes gradually, friction is taken to act as in that uniform flow.

\begin{align}
  S_{f,\mathrm{mean}} &=  \frac{ S_{f1} + S_{f2} }{ 2 } \\
    &= \frac{ 0.0003{\color{gray}{00}} + 0.000349 }{ 2 } \notag \\
    &= 0.0003{\color{gray}{25}}\,{\color{gray}{{\scriptstyle \pm\,0.000020}}} \notag
\end{align}

Direct step method (Chow, 1959):

\begin{align}
  \Delta{}x &=  \frac{  E_{2} - E_{1}  }{  S_{0} - S_{f,\mathrm{mean}}  } \\
    &= \frac{  1.5692\ \mathrm{m} - 1.6{\color{gray}{28}}\ \mathrm{m}  }{  0.0016 - 0.0003{\color{gray}{25}}  } \notag \\
    &= \left(-{\color{gray}{46}}\,{\color{gray}{{\scriptstyle \pm\,41}}}\right)\ \mathrm{m} \notag
\end{align}

where $\Delta{}x$ is the length of the reach, positive downstream from section 1 to section 2; $E_{2}$ is the specific energy at the second depth; $E_{1}$ is the specific energy at the first depth; $S_{0}$ is the slope of the channel bed, the drop per length; and $S_{f,\mathrm{mean}}$ is the mean of the friction slopes at the two depths. It is the energy balance across a short reach, with the friction slope taken as the mean of the two ends'. Divide the range of depths into steps, work each, and add the lengths; more steps follow the curve of the surface more closely. A negative length is upstream.

Every step, with distances positive downstream:

| y (m) | A (m²) | R_h (m) | V (m/s) | E (m) | S_f | mean S_f | Δx (m) | x (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.6 | 14.72 | 1.119 | 0.7473 | 1.6285 | 0.0003005 |  |  | 0 |
| 1.538 | 13.95 | 1.084 | 0.7884 | 1.5692 | 0.000349 | 0.0003247 | -46.49 | -46.487 |
| 1.475 | 13.2 | 1.048 | 0.8333 | 1.5104 | 0.0004076 | 0.0003783 | -48.12 | -94.608 |
| 1.413 | 12.47 | 1.012 | 0.8824 | 1.4522 | 0.000479 | 0.0004433 | -50.31 | -144.92 |
| 1.35 | 11.74 | 0.9757 | 0.9366 | 1.3947 | 0.0005665 | 0.0005227 | -53.36 | -198.28 |
| 1.288 | 11.04 | 0.939 | 0.9963 | 1.3381 | 0.0006748 | 0.0006206 | -57.8 | -256.08 |
| 1.225 | 10.35 | 0.9018 | 1.063 | 1.2826 | 0.0008101 | 0.0007424 | -64.76 | -320.84 |
| 1.163 | 9.678 | 0.8642 | 1.137 | 1.2284 | 0.0009809 | 0.0008955 | -76.95 | -397.79 |
| 1.1 | 9.02 | 0.8261 | 1.22 | 1.1758 | 0.001199 | 0.00109 | -103 | -500.83 |

The steps add up to -500.83 m. The integral gives -501.05 m, which the steps are within 0.044 % of; more steps bring the two together.

<hr data-kilojoule-notes width="25%" align="left">

<small data-kilojoule-note="1"><sup>†</sup> No published uncertainty was found for Friction slope (Manning).</small>
