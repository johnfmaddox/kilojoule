\begin{align}
  \mathrm{canal} &=  \mathrm{ \underset{ channels }{ Channel } }\left( \mathrm{ \underset{ channels }{ Trapezoid } }\left( \mathrm{ b } = 6\ \mathrm{m}, \mathrm{ z } = 2 \right), \mathrm{ Q } = 11\ \frac{\mathrm{m}^{3}}{\mathrm{s}}, \mathrm{ n } = 0.025, \mathrm{ slope } = 0.0016 \right)  =  Channel(Trapezoid(b=6 m, z=2), Q=11 m³/s, n=0.025, slope=0.0016)  
\end{align}

**Uniform flow.** Where the depth stays the same along a channel, the bed's slope supplies just the head that friction uses, and Manning's equation gives the velocity from the depth:

Manning's equation (Chow, 1959):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  V &=   \frac{ k_{n} }{ n }  \cdot  {R_h}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{S_0} 
\end{align}


where $V$ is the mean velocity; $n$ is Manning's roughness coefficient; $R_h$ is the hydraulic radius; and $S_0$ is the slope of the channel bed, the drop per length. In uniform flow the bed's slope supplies just the head that friction uses, and the depth, the normal depth, stays the same along the channel. $n$ is about 0.010 for glass or plastic, 0.012 for finished concrete, 0.014 for unfinished concrete, 0.013 for cast iron, 0.022 for corrugated metal and clean earth, 0.030 for clean natural streams and 0.05 or more for weedy ones.

The area and the hydraulic radius both change with the depth, so the depth that carries a flow rate, the normal depth, has no closed form. It was found by Brent's method, which closes in on the depth where the flow rate by Manning's equation is the one given:

| Result | |
| --- | --- |
| normal depth | 1.0157 m |

At that depth the flow rate comes back:

Flow area of a channel section, for section = trapezoid:

\begin{align}
  A_{n} &=   \left( b +  z  \cdot  y_{n}  \right)  \cdot  y_{n}  \\
    &=  \left( 6\ \mathrm{m} +  2.0  \cdot  1.0157\ \mathrm{m}  \right)  \cdot  1.0157\ \mathrm{m} \notag \\
    &= 8.1571\ \mathrm{m}^{2} \notag
\end{align}

where $A_{n}$ is the cross-sectional area of the flow, $b$ is the width of the bed, $z$ is the side slope: how far a side goes out for a unit it rises, and $y_{n}$ is the depth of the flow. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$: the trapezoid's equation gives theirs.

Wetted perimeter of a channel section, for section = trapezoid:

\begin{align}
  P_{n} &=  b +   2  \cdot  y_{n}   \cdot  \sqrt{1 + {z}^{2}}  \\
    &= 6\ \mathrm{m} +   2  \cdot  1.0157\ \mathrm{m}   \cdot  \sqrt{1 + {2.0}^{2}} \notag \\
    &= 10.542\ \mathrm{m} \notag
\end{align}

where $P_{n}$ is the wetted perimeter. The free surface isn't counted: it doesn't resist the flow. A rectangle is a trapezoid with $z = 0$, and a triangle one with $b = 0$.

Hydraulic radius:

\begin{align}
  R_{n} &=  \frac{ A_{n} }{ P_{n} } \\
    &= \frac{ 8.1571\ \mathrm{m}^{2} }{ 10.542\ \mathrm{m} } \notag \\
    &= 0.77376\ \mathrm{m} \notag
\end{align}

A quarter of the hydraulic diameter. The free surface is not part of the wetted perimeter. For a wide channel it is nearly the depth; for a rectangular one of width $b$ and depth $y$, $b\,y/(b + 2\,y)$.

Manning's equation (Chow, 1959):<sup data-kilojoule-note="1">†</sup>

\begin{align}
  V_{n} &=    \frac{ k_{n} }{ n }  \cdot  {R_{n}}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{S_{0}}  \\
    &=   \frac{ 1.0\ \frac{\mathrm{m}^{1/3}}{\mathrm{s}} }{ 0.025 }  \cdot  {\left(0.77376\ \mathrm{m} \right)}^{\frac{ 2 }{ 3 }}   \cdot  \sqrt{0.0016} \notag \\
    &= 1.3485\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

where $V_{n}$ is the mean velocity; $n$ is Manning's roughness coefficient; and $S_{0}$ is the slope of the channel bed, the drop per length. In uniform flow the bed's slope supplies just the head that friction uses, and the depth, the normal depth, stays the same along the channel. $n$ is about 0.010 for glass or plastic, 0.012 for finished concrete, 0.014 for unfinished concrete, 0.013 for cast iron, 0.022 for corrugated metal and clean earth, 0.030 for clean natural streams and 0.05 or more for weedy ones.

\begin{align}
  \dot{V}_{n} &=   V_{n}  \cdot  A_{n}  \\
    &=  1.3485\ \frac{\mathrm{m}}{\mathrm{s}}  \cdot  8.1571\ \mathrm{m}^{2} \notag \\
    &= 11.0\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \notag
\end{align}

**Critical flow.** The flow is critical where its Froude number is 1, which is where its specific energy is least for the flow rate:

Critical flow in a channel of any section:

\begin{align}
  \dot{V} &= \sqrt{\frac{  g  \cdot  {A}^{3}  }{ B }}
\end{align}


where $\dot{V}$ is the volume flow rate, $g$ is the gravitational acceleration, $A$ is the cross-sectional area of the flow at the critical depth, and $B$ is the width of the water surface at the critical depth. It is where the specific energy is least for the flow rate, and where a small wave can just hold its place against the flow. In a rectangular channel it gives the critical depth in closed form; in any other the area and the surface's width change with the depth, and the critical depth is found numerically.

The area and the width of the surface change with the depth, so the critical depth was found by Brent's method too:

| Result | |
| --- | --- |
| critical depth | 0.64864 m |

At that depth the flow rate comes back:

Flow area of a channel section, for section = trapezoid:

\begin{align}
  A_{c} &=   \left( b +  z  \cdot  y_{c}  \right)  \cdot  y_{c}  \\
    &=  \left( 6\ \mathrm{m} +  2.0  \cdot  0.64864\ \mathrm{m}  \right)  \cdot  0.64864\ \mathrm{m} \notag \\
    &= 4.7333\ \mathrm{m}^{2} \notag
\end{align}

where $A_{c}$ is the cross-sectional area of the flow and $y_{c}$ is the depth of the flow. A rectangle is a trapezoid whose sides are vertical, $z = 0$, and a triangle is one with no bed, $b = 0$: the trapezoid's equation gives theirs.

Surface width of a channel section, for section = trapezoid:

\begin{align}
  B_{c} &=  b +   2  \cdot  z   \cdot  y_{c}  \\
    &= 6\ \mathrm{m} +   2  \cdot  2.0   \cdot  0.64864\ \mathrm{m} \notag \\
    &= 8.5945\ \mathrm{m} \notag
\end{align}

where $B_{c}$ is the width of the water surface. It is the rate at which the flow area grows with the depth, which is why it is in the Froude number of a channel that isn't rectangular.

Critical flow in a channel of any section:

\begin{align}
  \dot{V}_{c} &=  \sqrt{\frac{  g  \cdot  {A_{c}}^{3}  }{ B_{c} }} \\
    &= \sqrt{\frac{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  {\left(4.7333\ \mathrm{m}^{2} \right)}^{3}  }{ 8.5945\ \mathrm{m} }} \notag \\
    &= 11.0\ \frac{\mathrm{m}^{3}}{\mathrm{s}} \notag
\end{align}

where $\dot{V}_{c}$ is the volume flow rate, $A_{c}$ is the cross-sectional area of the flow at the critical depth, $B_{c}$ is the width of the water surface at the critical depth, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It is where the specific energy is least for the flow rate, and where a small wave can just hold its place against the flow. In a rectangular channel it gives the critical depth in closed form; in any other the area and the surface's width change with the depth, and the critical depth is found numerically.

The normal depth is above the critical depth, so uniform flow is subcritical: the slope is mild.

<hr data-kilojoule-notes width="25%" align="left">

<small data-kilojoule-note="1"><sup>†</sup> No published uncertainty was found for Manning's equation.</small>
