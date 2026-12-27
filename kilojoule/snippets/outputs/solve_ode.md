\begin{align}
  t &=  \text{variable}\ \left[ \mathrm{min} \right] 
\end{align}

\begin{align}
  {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} &=  {?}\left( t \right)\ \mathrm{{}^{\circ}C} 
\end{align}

\begin{align}
   \tau  \cdot  \frac{ \mathrm{d} {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} }{ \mathrm{d} t }  &= -\left(  {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} - T_{\infty}  \right)
\end{align}

\begin{align}
  T_{c}\left( t_{0} \right) &= T_{i} \\
  T_{c}\left( 0\ \mathrm{min} \right) &= 88\ \mathrm{{}^{\circ}C} \\
  88.0\ \mathrm{{}^{\circ}C} &= 88\ \mathrm{{}^{\circ}C} \quad \checkmark
\end{align}

**Solved** lines 4 and 5 for $T_{c}$, symbolically:

\begin{align}
  \int \frac{ \mathrm{d} T_{c} }{ T_{c} - T_{\infty} } &= - \int \frac{ \mathrm{d} t }{ \tau } \qquad \text{(separating the variables)} \\
  \ln{\left(T_{c} - T_{\infty} \right)} &= - \frac{t}{\tau} + C \qquad \text{(integrating)} \\
  T_{c}\left( t \right) &= C_{1} \cdot e^{- \frac{t}{\tau}} + T_{\infty} \qquad \text{(general solution)} \\
  C_{1} + T_{\infty} &= T_{i} \qquad \text{(line 5)} \\
  C_{1} &= T_{i} - T_{\infty} \\
  T_{c}\left( t \right) &= \left(T_{i} - T_{\infty}\right) \cdot e^{- \frac{t}{\tau}} + T_{\infty} \\
  T_{c}\left( t \right) &= \left( 22.0 + 66.0 e^{- 0.028571 t} \right)\ \mathrm{{}^{\circ}C}\quad \left( t\ \text{in}\ \mathrm{min} \right)
\end{align}

\begin{align}
  T_{c,1} &=  T_{c}\left( t_{1} \right)  = T_{c}\left( 30\ \mathrm{min} \right) = 50.009\ \mathrm{{}^{\circ}C}
\end{align}
