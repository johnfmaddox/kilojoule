\begin{align}
  t &=  \text{variable}\ \left[ \mathrm{min} \right] 
\end{align}

\begin{align}
  T_{c} &=  f\left( t \right)\ \mathrm{{}^{\circ}C} 
\end{align}

\begin{align}
   \tau  \cdot  \frac{ \mathrm{d} T_{c} }{ \mathrm{d} t }  &= -\left(  T_{c} - T_{\infty}  \right)
\end{align}

\begin{align}
  T_{c}\left( t_{0} \right) &= T_{i}
\end{align}

**Solved** lines 4 and 5 for $T_{c}$, symbolically:

\begin{gather}
  \begin{aligned}
    \int \frac{ \mathrm{d} T_{c} }{ T_{c} - T_{\infty} } &= - \int \frac{ \mathrm{d} t }{ \tau } \qquad \text{(separating the variables)} \\
    &= - \frac{1}{\tau} \int \,\mathrm{d} t \qquad \text{(moving the constants out of the integral)}
  \end{aligned} \notag \\
  \ln{\left(T_{c} - T_{\infty} \right)} = - \frac{t}{\tau} + C \qquad \text{(integrating)} \notag \\
  T_{c}\left( t \right) = C_{1} \cdot e^{- \frac{t}{\tau}} + T_{\infty} \qquad \text{(general solution)} \notag \\
  T_{c}\left( t_{0} \right) = T_{i} \qquad \text{(initial condition: known temperature, line 5)} \notag \\
  C_{1} + T_{\infty} = T_{i} \qquad \text{(from the general solution)} \notag \\
  C_{1} = T_{i} - T_{\infty} \qquad \text{(solving for the constant)} \notag \\
  \begin{aligned}
    T_{c}\left( t \right) &= \left(T_{i} - T_{\infty}\right) \cdot e^{- \frac{t}{\tau}} + T_{\infty} \qquad \text{(putting the constant in)} \\
    &= \left( 22.0 + 66.0 e^{- 0.028571 t} \right)\ \mathrm{{}^{\circ}C}\quad \left( t\ \text{in}\ \mathrm{min} \right)
  \end{aligned}
\end{gather}

**Checked** line 5 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:

\begin{align}
  T_{c}\left( t_{0} \right) &= T_{i} \notag \\
  T_{c}\left( 0\ \mathrm{min} \right) &= 88\ \mathrm{{}^{\circ}C} \notag \\
  88.0\ \mathrm{{}^{\circ}C} &= 88\ \mathrm{{}^{\circ}C} \quad \checkmark
\end{align}

\begin{align}
  T_{c,1} &=  T_{c}\left( t_{1} \right)  = T_{c}\left( 30\ \mathrm{min} \right) = 50.009\ \mathrm{{}^{\circ}C}
\end{align}
