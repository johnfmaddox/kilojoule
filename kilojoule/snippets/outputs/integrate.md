\begin{align}
  t &=  \text{variable}\ \left[ \mathrm{min} \right] 
\end{align}

\begin{align}
  Q_{\mathrm{total}} &=  \int_{ t_{0} }^{ t_{1} }  \dot{Q}_{0}  \cdot  \mathrm{ exp }\left( \frac{ -t }{ \tau } \right)  \,\mathrm{d} t \\
    &= \dot{Q}_{0} \int_{ t_{0} }^{ t_{1} } e^{- \frac{t}{\tau}} \,\mathrm{d} t \notag \\
    &= \dot{Q}_{0} \left[ - \tau \cdot e^{- \frac{t}{\tau}} \right]_{ t_{0} }^{ t_{1} } \notag \\
    &= \dot{Q}_{0} \cdot \tau \cdot \left(1 - e^{- \frac{t_{1}}{\tau}}\right) \notag \\
    &= 2\ \mathrm{kW} \cdot 35\ \mathrm{min} \cdot \left(1 - e^{- \frac{60\ \mathrm{min}}{35\ \mathrm{min}}}\right) \notag \\
    &= 3443.6\ \mathrm{kJ} \notag
\end{align}
