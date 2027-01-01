**Dimensional analysis.** Each variable's dimensions, as the power of each base dimension in it, make the dimensional matrix:

| | F | rho | V | D | mu |
| --- | --- | --- | --- | --- | --- |
| M | 1 | 1 | 0 | 0 | 1 |
| L | 1 | -3 | 1 | 1 | -1 |
| T | -2 | 0 | -1 | 0 | -1 |

Its rank is 3: that many of the variables' dimensions are independent. By the Buckingham Pi theorem, the variables make as many dimensionless groups as there are variables beyond the rank:

Buckingham $\Pi$ theorem (Buckingham, 1914):

\begin{align}
  k &=  n - r 
\end{align}


where $k$ is the number of independent dimensionless groups, $n$ is the number of variables, and $r$ is the rank of the dimensional matrix. A relation among $n$ variables can be written as a relation among the $k$ groups alone, whatever the relation is. The rank is the number of base dimensions the variables have among them, unless some of those dimensions only occur together. A model and its prototype behave alike where their groups are equal.

Buckingham $\Pi$ theorem (Buckingham, 1914):

\begin{align}
  k &=   5 - 3   = 2 
\end{align}

where $k$ is the number of independent dimensionless groups. A relation among $n$ variables can be written as a relation among the $k$ groups alone, whatever the relation is. The rank is the number of base dimensions the variables have among them, unless some of those dimensions only occur together. A model and its prototype behave alike where their groups are equal.

The repeating variables, rho, V, D, have all 3 independent dimensions among them and make no group by themselves. Each other variable is multiplied by powers of them, chosen so that every base dimension cancels:

| Group | | Is |
| --- | --- | --- |
| $\Pi_1$ | $\frac{F}{\rho\,V^{2}\,D^{2}}$ | force coefficient, as a drag or lift coefficient is |
| $\Pi_2$ | $\frac{\mu}{\rho\,V\,D}$ | 1 over the Reynolds number |

The relation among the variables is then a relation among the groups alone: one of them is a function of the others. A model and its prototype behave alike where their groups are equal.
