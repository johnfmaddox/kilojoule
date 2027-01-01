\begin{align}
  \mathrm{gel} &=  \mathrm{ \underset{ rheology }{ PowerLaw } }\left( \mathrm{ K } = 2.5\ \mathrm{Pa} \cdot \mathrm{s}^{0.6}, \mathrm{ n } = 0.6, \mathrm{ rho } = 1050\ \frac{\mathrm{kg}}{\mathrm{m}^{3}} \right)  =  PowerLaw(K=2.5 Pa⋅s⁰⋅⁶, n=0.6)  
\end{align}

\begin{align}
  \mathrm{flow} &=  \mathrm{ \underset{ rheology }{ PipeFlow } }\left( \mathrm{gel}, \mathrm{ D } = 5\ \mathrm{cm}, \mathrm{ L } = 20\ \mathrm{m} \right)  = \mathrm{ \underset{ rheology }{ PipeFlow } }\left(  PowerLaw(K=2.5 Pa⋅s⁰⋅⁶, n=0.6) , \mathrm{ D } = 5\ \mathrm{cm}, \mathrm{ L } = 20\ \mathrm{m} \right) =  PipeFlow(PowerLaw(K=2.5 Pa⋅s⁰⋅⁶, n=0.6), D=5 cm, not solved) 
\end{align}

**A power-law fluid in a pipe.** Its shear stress goes as a power of the shear rate:

Power-law fluid:

\begin{align}
  \tau &=  K  \cdot  {\left(\frac{ \dot{\gamma} }{ \gamma_{0} }\right)}^{n} 
\end{align}


where $\tau$ is the shear stress; $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$; $\dot{\gamma}$ is the shear rate; and $n$ is the flow behavior index. With $n$ below 1 the fluid thins as it is sheared, as paints, polymer solutions and food pastes do; above 1 it thickens; at 1 it is Newtonian, and $K$ is its viscosity. The model fits a range of shear rates and fails at very low and very high ones, where real fluids level off.

\begin{align}
  V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
    &= \frac{ 2.0\ \frac{\mathrm{l}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(5\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{l} } \right) \notag \\
    &= 1.0186\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

Metzner and Reed's generalized Reynolds number is the one that puts the laminar friction factor of any power-law fluid on the Newtonian line, 64 over it:

Generalized Reynolds number (Metzner and Reed) (Metzner and Reed, 1955):

\begin{align}
  Re_{\mathrm{MR}} &=  \frac{   \rho  \cdot  {V}^{2}   \cdot  {\left(\frac{  D  \cdot  \gamma_{0}  }{ V }\right)}^{n}  }{   K  \cdot  {8}^{\left( n - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  n  + 1 }{  4  \cdot  n  }\right)}^{n}  } \\
    &= \frac{   1050\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  {\left(1.0186\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  {\left(\frac{  5\ \mathrm{cm}  \cdot  1.0\ \frac{1}{\mathrm{s}}  }{ 1.0186\ \frac{\mathrm{m}}{\mathrm{s}} }\right)}^{0.6}  }{   2.5\ \mathrm{Pa}  \cdot  {8}^{\left( 0.6 - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  0.6  + 1 }{  4  \cdot  0.6  }\right)}^{0.6}  } \notag \\
    &= 14{\color{gray}{9.6}}\,{\color{gray}{{\scriptstyle \pm\,3.4}}} \notag
\end{align}

where $Re_{\mathrm{MR}}$ is the generalized Reynolds number; $\rho$ is the density of the fluid; $V$ is the mean velocity; $D$ is the pipe diameter; $n$ is the flow behavior index; and $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$. At $n = 1$ it is the ordinary Reynolds number. The flow is laminar below about 2100, as for a Newtonian fluid; the limit rises somewhat as $n$ falls.

It is below 2100, so the flow is laminar, and the momentum balance with the power law has an exact solution:

Laminar pipe flow of a power-law fluid:

\begin{align}
  \Delta{}p &=   \frac{   4  \cdot  K   \cdot  L  }{ D }  \cdot  {\left(\frac{  \frac{  8  \cdot  V  }{  D  \cdot  \gamma_{0}  }  \cdot  \left(  3  \cdot  n  + 1 \right)  }{  4  \cdot  n  }\right)}^{n}  \\
    &=  \frac{   4  \cdot  2.5\ \mathrm{Pa}   \cdot  20\ \mathrm{m}  }{ 5\ \mathrm{cm} }  \cdot  {\left(\frac{  \frac{  8  \cdot  1.0186\ \frac{\mathrm{m}}{\mathrm{s}}  }{  5\ \mathrm{cm}  \cdot  1.0\ \frac{1}{\mathrm{s}}  }  \cdot  \left(  3  \cdot  0.6  + 1 \right)  }{  4  \cdot  0.6  }\right)}^{0.6} \notag \\
    &= \left(9{\color{gray}{3.2}}\,{\color{gray}{{\scriptstyle \pm\,2.1}}}\right)\ \mathrm{kPa} \notag
\end{align}

where $\Delta{}p$ is the pressure drop and $L$ is the length of the pipe. It is the momentum balance with the power law, solved exactly. The term raised to the power $n$ is the shear rate at the wall, which is above a Newtonian fluid's $8\,V/D$ where $n$ is below 1. At $n = 1$ it is the Hagen-Poiseuille equation.

The shear stress at the wall balances the pressure drop:

\begin{align}
  \tau_{w} &=  \frac{  D  \cdot  \Delta{}p  }{  4  \cdot  L  } \\
    &= \frac{  5\ \mathrm{cm}  \cdot  9{\color{gray}{3.2}}\ \mathrm{kPa}  }{  4  \cdot  20\ \mathrm{m}  } \cdot \left( \frac{ 10\ \mathrm{Pa} }{ 1\ \mathrm{cm} \cdot \mathrm{kPa}/\mathrm{m} } \right) \notag \\
    &= \left(5{\color{gray}{8.3}}\,{\color{gray}{{\scriptstyle \pm\,1.3}}}\right)\ \mathrm{Pa} \notag
\end{align}

The velocity across the pipe is flatter than a parabola where n is below 1:

Velocity profile of a power-law fluid in a pipe:

\begin{align}
  u &=  \frac{  V  \cdot  \left(  3  \cdot  n  + 1 \right)  }{ n + 1 }  \cdot  \left(  1 - {\left(\frac{ r }{ R }\right)}^{\frac{ n + 1 }{ n }}  \right) 
\end{align}


where $u$ is the velocity at the radius, $V$ is the mean velocity, $n$ is the flow behavior index, $r$ is the distance from the pipe's axis, and $R$ is the radius of the pipe. At $n = 1$ it is the parabola, with twice the mean velocity at the axis. As $n$ falls the profile flattens toward a plug, and the velocity at the axis falls toward the mean.
