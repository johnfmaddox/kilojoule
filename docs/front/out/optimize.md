\begin{align*}
  {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}} &=  {??}\ \mathrm{mm} 
\end{align*}

\begin{align*}
  \mathrm{cost} &=   \mathrm{price}_{\mathrm{ins}}  \cdot  L_{\mathrm{ins}}  + \frac{    \mathrm{price}_{\mathrm{heat}}  \cdot  t_{\mathrm{life}}   \cdot  k_{\mathrm{ins}}   \cdot  \Delta{}T  }{ L_{\mathrm{ins}} } 
\end{align*}

**Minimized** $\mathrm{cost}$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}} \in \left[ 20.0\ \mathrm{mm},\ 300.0\ \mathrm{mm} \right]$: symbolically, where its derivative is zero and at the ends of the range; 3 points evaluated, and 19 more for the plot.

\begin{align*}
  \mathrm{cost} &= \frac{0.4 {{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}}^{2} + 8415}{{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}} \\
  \frac{d \mathrm{cost}}{d {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}} &= 0.8 - \frac{0.4 {{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}}^{2} + 8415}{{{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}}^{2}} = 0
\end{align*}

It's zero at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}} = 145.05\ \mathrm{mm}$. The formula has $\mathrm{cost}$ in USD/m² and ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}}$ in mm. Compared with the ends of the range, where $\mathrm{cost} = \left(42{\color{gray}{8.8}}\,{\color{gray}{{\scriptstyle \pm\,7.2}}}\right)\ \frac{\mathrm{USD}}{\mathrm{m}^{2}}$ at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}} = 20.0\ \mathrm{mm}$ and $\mathrm{cost} = \left(148{\color{gray}{.05}}\,{\color{gray}{{\scriptstyle \pm\,0.48}}}\right)\ \frac{\mathrm{USD}}{\mathrm{m}^{2}}$ at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu L_{\mathrm{ins}}}}} = 300.0\ \mathrm{mm}$, it's the smallest.

\begin{align*}
  \mathrm{cost} &= \left(116{\color{gray}{.04}}\,{\color{gray}{{\scriptstyle \pm\,0.99}}}\right)\ \frac{\mathrm{USD}}{\mathrm{m}^{2}} \\
  L_{\mathrm{ins}} &= 145.05\ \mathrm{mm}
\end{align*}

**Worked out** line 3 with the values found:

\begin{align*}
  \mathrm{cost} &=   \mathrm{price}_{\mathrm{ins}}  \cdot  L_{\mathrm{ins}}  + \frac{    \mathrm{price}_{\mathrm{heat}}  \cdot  t_{\mathrm{life}}   \cdot  k_{\mathrm{ins}}   \cdot  \Delta{}T  }{ L_{\mathrm{ins}} } \\
    &= 400\ \frac{\mathrm{USD}}{\mathrm{m}^{3}}  \cdot  145.05\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) + \frac{    0.060\ \frac{\mathrm{USD}}{\mathrm{kWh}}  \cdot  10\ \mathrm{a}   \cdot  0.040\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}   \cdot  40\ \mathrm{\Delta {}^{\circ}C}  }{ 145.05\ \mathrm{mm} } \cdot \left( \frac{ 8766\ \mathrm{kWh} \cdot \mathrm{mm} }{ 1\ \mathrm{m} \cdot \mathrm{W} \cdot \mathrm{a} } \right) \\
    &= \left(116{\color{gray}{.04}}\,{\color{gray}{{\scriptstyle \pm\,0.99}}}\right)\ \frac{\mathrm{USD}}{\mathrm{m}^{2}}
\end{align*}

<figure style="text-align:center"><img src="_static/front/optimize-1.png" alt="cost against L_ins: minimizing it over L_ins" style="max-width:100%"><figcaption>cost against L_ins: minimizing it over L_ins</figcaption></figure>
