\begin{align*}
  t &=  \text{variable}\ \left[ \mathrm{min} \right] 
\end{align*}

\begin{align*}
  T_{c} &=  f\left( t \right)\ \mathrm{{}^{\circ}C} 
\end{align*}

\begin{align*}
   \tau  \cdot  \frac{ \mathrm{d} T_{c} }{ \mathrm{d} t }  &= -\left(  T_{c} - T_{\mathrm{room}}  \right)
\end{align*}

\begin{align*}
  T_{c}\left( 0\ \mathrm{min} \right) &= 88\ \mathrm{{}^{\circ}C}
\end{align*}

**Solved** lines 4 and 5 for $T_{c}$, symbolically:

\begin{gather*}
  \begin{aligned}
    \int \frac{ \mathrm{d} T_{c} }{ T_{c} - T_{\mathrm{room}} } &= - \int \frac{ \mathrm{d} t }{ \tau } \qquad \text{(separating the variables)} \\
    &= - \frac{1}{\tau} \int \,\mathrm{d} t \qquad \text{(moving the constants out of the integral)}
  \end{aligned} \\
  \ln{\left(T_{c} - T_{\mathrm{room}} \right)} = - \frac{t}{\tau} + C \qquad \text{(integrating)} \\
  T_{c}\left( t \right) = C_{1} \cdot e^{- \frac{t}{\tau}} + T_{\mathrm{room}} \qquad \text{(general solution)} \\
  T_{c}\left( 0\ \mathrm{min} \right) = 88\ \mathrm{{}^{\circ}C} \qquad \text{(initial condition: known temperature, line 5)} \\
  C_{1} + T_{\mathrm{room}} = 88\ \mathrm{{}^{\circ}C} \qquad \text{(from the general solution)} \\
  C_{1} = 88\ \mathrm{{}^{\circ}C} - T_{\mathrm{room}} \qquad \text{(solving for the constant)} \\
  \begin{aligned}
    T_{c}\left( t \right) &= \left(88\ \mathrm{{}^{\circ}C} - T_{\mathrm{room}}\right) \cdot e^{- \frac{t}{\tau}} + T_{\mathrm{room}} \qquad \text{(putting the constant in)} \\
    &= \left( 22.0 + 66.0 e^{- 0.028571 t} \right)\ \mathrm{{}^{\circ}C}\quad \left( t\ \text{in}\ \mathrm{min} \right)
  \end{aligned}
\end{gather*}

**Checked** line 5 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:

\begin{align*}
  T_{c}\left( 0\ \mathrm{min} \right) &= 88\ \mathrm{{}^{\circ}C} \\
  88.0\ \mathrm{{}^{\circ}C} &= 88\ \mathrm{{}^{\circ}C} \quad \checkmark
\end{align*}

\begin{align*}
  T_{30} &=  T_{c}\left( 30\ \mathrm{min} \right)  = 50.009\ \mathrm{{}^{\circ}C} 
\end{align*}
