\begin{align*}
  t &=  \text{variable}\ \left[ \mathrm{min} \right] 
\end{align*}

\begin{align*}
  {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} &=  {?}\left( t \right)\ \mathrm{{}^{\circ}C} 
\end{align*}

\begin{align*}
   \tau  \cdot  \frac{ \mathrm{d} {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} }{ \mathrm{d} t }  &= -\left(  {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{c}}}} - T_{\mathrm{room}}  \right)
\end{align*}

\begin{align*}
  T_{c}\left( 0\ \mathrm{min} \right) &= 88\ \mathrm{{}^{\circ}C} \\
  88.0\ \mathrm{{}^{\circ}C} &= 88\ \mathrm{{}^{\circ}C} \quad \checkmark
\end{align*}

**Solved** lines 4 and 5 for $T_{c}$, symbolically:

\begin{align*}
  \int \frac{ \mathrm{d} T_{c} }{ T_{c} - T_{\mathrm{room}} } &= - \int \frac{ \mathrm{d} t }{ \tau } \qquad \text{(separating the variables)} \\
  \ln{\left(T_{c} - T_{\mathrm{room}} \right)} &= - \frac{t}{\tau} + C \qquad \text{(integrating)} \\
  T_{c}\left( t \right) &= C_{1} \cdot e^{- \frac{t}{\tau}} + T_{\mathrm{room}} \qquad \text{(general solution)} \\
  C_{1} + T_{\mathrm{room}} &= 361.15 \qquad \text{(line 5)} \\
  C_{1} &= 361.15 - T_{\mathrm{room}} \\
  T_{c}\left( t \right) &= \left(361.15 - T_{\mathrm{room}}\right) \cdot e^{- \frac{t}{\tau}} + T_{\mathrm{room}} \\
  T_{c}\left( t \right) &= \left( 22.0 + 66.0 e^{- 0.028571 t} \right)\ \mathrm{{}^{\circ}C}\quad \left( t\ \text{in}\ \mathrm{min} \right)
\end{align*}

\begin{align*}
  T_{30} &=  T_{c}\left( 30\ \mathrm{min} \right)  = 50.009\ \mathrm{{}^{\circ}C} 
\end{align*}
