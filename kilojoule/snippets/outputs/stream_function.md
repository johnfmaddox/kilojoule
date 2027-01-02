\begin{align}
  x &=  \text{variable}\ \left[ \mathrm{m} \right] 
\end{align}

\begin{align}
  y &=  \text{variable}\ \left[ \mathrm{m} \right] 
\end{align}

\begin{align}
  \boldsymbol{V} &=  \begin{pmatrix} a  \cdot  x  +  b  \cdot  y  \\   b  \cdot  x  -  a  \cdot  y  \end{pmatrix}  = \begin{pmatrix}2 x + 3 y\\ 
3 x - 2 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}} 
\end{align}

\begin{align}
  \mathrm{flow} &=  \mathrm{ \underset{ flow }{ Field } }\left( \boldsymbol{V}, \text{Cartesian coordinates}\ \left( x,\ y \right) \right)  = \mathrm{ \underset{ flow }{ Field } }\left( \begin{pmatrix}2 x + 3 y\\ 
3 x - 2 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}}, \text{Cartesian coordinates}\ \left( x,\ y \right) \right) =  Field(a velocity field of x, y) 
\end{align}

The velocity, with its components along x and y:

\begin{align}
  \boldsymbol{V} &=  \begin{pmatrix}u \\ v\end{pmatrix}  = \begin{pmatrix}2 x + 3 y\\ 
3 x - 2 y\end{pmatrix}\ \frac{\mathrm{m}}{\mathrm{s}} 
\end{align}

**The stream function**

A flow of constant density conserves mass where its velocity has no divergence:

Continuity of a flow of constant density:

\begin{align}
  \frac{ \partial u }{ \partial x } + \frac{ \partial v }{ \partial y } &= 0
\end{align}


where $u$ is $x$ component of the velocity, $x$ is the position along $x$, $v$ is $y$ component of the velocity, and $y$ is the position along $y$. The left side is the rate at which a fluid element's volume grows, for a unit of its volume: the sum of the rates at which it stretches along $x$ and along $y$. A velocity field that satisfies it has a stream function.

\begin{align}
  \mathrm{div}_{V} &=  \nabla \cdot \boldsymbol{V}  = 0.0\ \frac{1}{\mathrm{s}} 
\end{align}

It is zero, so a stream function exists, whose derivatives are the velocity's components:

Stream function:

\begin{align}
  u &= \frac{ \partial \psi }{ \partial y }
\end{align}


where $u$ is $x$ component of the velocity, $\psi$ is the stream function, and $y$ is the position along $y$. With $v = -\partial\psi/\partial x$ for the $y$ component, the velocity it gives conserves mass whatever the function is. It is constant along each streamline, and its difference between two streamlines is the volume flow rate between them for a unit of depth.

\begin{align}
  v &= -\frac{ \partial \psi }{ \partial x }
\end{align}

Integrating the first over y, with x held, gives it up to a function of x alone, f:

\begin{align}
  \psi_{1} &=  \int u \,\mathrm{d} y  = \int \left( 2 x + 3 y \right)\ \frac{\mathrm{m}}{\mathrm{s}} \,\mathrm{d} y = \left( 2 x y + \frac{3 y^{2}}{2} \right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
\end{align}

The second then gives that function's slope:

\begin{align}
  f' &=   -v - \frac{ \partial \psi_{1} }{ \partial x }  \\
    &=  -\left( \left( 3 x - 2 y \right)\ \frac{\mathrm{m}}{\mathrm{s}} \right) - \frac{ \partial \psi_{1} }{ \partial x } \notag \\
    &= - 3 x\ \frac{\mathrm{m}}{\mathrm{s}} \notag
\end{align}

It depends on x alone, as it must. Integrating it from x = 0:

\begin{align}
  f &=  \int_{ x_{0} }^{ x } f' \,\mathrm{d} x  = \int_{ 0\ \mathrm{m} }^{ x } - 3 x\ \frac{\mathrm{m}}{\mathrm{s}} \,\mathrm{d} x = - \frac{3 x^{2}}{2}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
\end{align}

\begin{align}
  \psi &=  \psi_{1} + f \\
    &= \left( 2 x y + \frac{3 y^{2}}{2} \right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} + \left( - \frac{3 x^{2}}{2}\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \right) \notag \\
    &= \left( - \frac{3 x^{2}}{2} + 2 x y + \frac{3 y^{2}}{2} \right)\ \frac{\mathrm{m}^{2}}{\mathrm{s}} \notag
\end{align}
