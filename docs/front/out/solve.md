\begin{align*}
  T_{s} &=  {?}\ \mathrm{{}^{\circ}C} 
\end{align*}

\begin{align*}
  q_{\mathrm{rad}} &=    \epsilon  \cdot  \sigma   \cdot  \left(  {T_{s}}^{4} - {T_{\mathrm{sky}}}^{4}  \right)  
\end{align*}

\begin{align*}
  q_{\mathrm{sun}} &=  h  \cdot  \left(  T_{s} - T_{\mathrm{air}}  \right)  + q_{\mathrm{rad}}
\end{align*}

**Solved** lines 3 and 4 for $q_{\mathrm{rad}}$, $T_{s}$, numerically:

\begin{align*}
  q_{\mathrm{rad}} &= 382.42\ \frac{\mathrm{W}}{\mathrm{m}^{2}} \\
  T_{s} &= 59.798\ \mathrm{{}^{\circ}C}
\end{align*}

**Worked out** line 3 with the solution:

\begin{align*}
  q_{\mathrm{rad}} &=    \epsilon  \cdot  \sigma   \cdot  \left(  {T_{s}}^{4} - {T_{\mathrm{sky}}}^{4}  \right)  \\
    &=    0.9   \cdot  5.6704\times 10^{-8}\ \frac{\mathrm{W}}{\left(\mathrm{K}^{4} \cdot \mathrm{m}^{2}\right)}   \cdot  \left(  {\left(332.95\ \mathrm{K} \right)}^{4} - {\left(263.15\ \mathrm{K} \right)}^{4}  \right) \\
    &= 382.42\ \frac{\mathrm{W}}{\mathrm{m}^{2}}
\end{align*}

**Checked** line 4 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:

\begin{align*}
  q_{\mathrm{sun}} &=  h  \cdot  \left(  T_{s} - T_{\mathrm{air}}  \right)  + q_{\mathrm{rad}} \\
  800\ \frac{\mathrm{W}}{\mathrm{m}^{2}} &=  12\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  \left(  59.798\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right)  + 382.42\ \frac{\mathrm{W}}{\mathrm{m}^{2}} \\
  800\ \frac{\mathrm{W}}{\mathrm{m}^{2}} &= 800.0\ \frac{\mathrm{W}}{\mathrm{m}^{2}} \quad \checkmark
\end{align*}
