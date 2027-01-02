---
title: Names and symbols
updated: 2026-12-27
---

# Names and symbols

A `%%kilojoule` cell shows each Python name as the symbol it reads as: `mdot_in` is $\dot{m}_ {\mathrm{in}}$ and `eta_th` is $\eta_{\mathrm{th}}$. The rules are few, and they follow how people already name variables. Pick names by the rules, and the equations come out the way a textbook writes them.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
-->

The examples below are `#=` lines, which show an equation without running it ([Shown equations](equations.md#shown-equations)), so each name is shown as its symbol with no value needed.

## Subscripts

An underscore starts a subscript. More underscores add to it, with commas between the parts. Digits at the end of the first part are a subscript too.

```python
%%kilojoule
#= T_2 = T_1 + q_in/c_p
#= c_p_air = c_p_dry + omega_1*c_p_vapor
#= T2 = T1*r_p**n
#= q_s = h_conv*(T_s - T_inf)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{2} &= T_{1} + \frac{ q_{\mathrm{in}} }{ c_{p} }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p,\mathrm{air}} &= c_{p,\mathrm{dry}} +  \omega_{1}  \cdot  c_{p,\mathrm{vapor}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{2} &=  T_{1}  \cdot  {r_{p}}^{n} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{s} &=  h_{\mathrm{conv}}  \cdot  \left(  T_{s} - T_{\infty}  \right) 
> \end{aligned}
> $$
<!-- kj:end -->

- A subscript that is a word is set upright, and a single letter in italics: `T_surface` against `T_s`.
- `inf` and `infty` are the infinity sign.
- A double underscore starts a superscript: `h__o` is $h^{o}$.

## Greek letters

A part that spells a Greek letter is that letter, in a name or in a subscript. A capital gives the capital where the capital has its own shape.

```python
%%kilojoule
#= eta_th = 1 - T_L/T_H
#= alpha = k/(rho*c_p)
#= Delta_p = rho*g*Delta_z
#= sigma_max = Omega**2*rho*r_o**2
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \eta_{\mathrm{th}} &=  1 - \frac{ T_{L} }{ T_{H} } 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \alpha &= \frac{ k }{  \rho  \cdot  c_{p}  }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}p &=   \rho  \cdot  g   \cdot  \Delta{}z 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{max}} &=   {\Omega}^{2}  \cdot  \rho   \cdot  {r_{o}}^{2} 
> \end{aligned}
> $$
<!-- kj:end -->

- The letters are `alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega`, the capitals `Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega`, and the variants `varepsilon varphi vartheta varrho varsigma varkappa varpi`.
- `lambda` is a word Python keeps for itself, so write `lamda`.
- `Nu` stays Nu, the Nusselt number: a capital that looks like a Latin letter is left as written.

## Dots, bars and primes

A part that ends in `dot`, `ddot`, `bar` or `prime` puts that mark on the rest of it. The same words as a part of their own mark the part before them.

```python
%%kilojoule
#= Qdot_in = mdot*(h_2 - h_1)
#= Nubar_L = hbar*L/k_f
#= x_ddot = F/m - c*x_dot/m
#= q_pprime = -k*dTdx
#= T_prime = T - T_bar
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{in}} &=  \dot{m}  \cdot  \left(  h_{2} - h_{1}  \right) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{Nu}_{L} &= \frac{  \overline{h}  \cdot  L  }{ k_{f} }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \ddot{x} &=  \frac{ F }{ m } - \frac{  c  \cdot  \dot{x}  }{ m } 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q'' &=  -k  \cdot  {\frac{dT}{dx}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T' &=  T - \overline{T} 
> \end{aligned}
> $$
<!-- kj:end -->

| Written | Shown |
| --- | --- |
| `mdot`, `m_dot` | $\dot{m}$ |
| `xddot`, `x_ddot` | $\ddot{x}$ |
| `hbar`, `h_bar`, `Nubar_D` | $\overline{h}$, $\overline{h}$, $\overline{Nu}_ {D}$ |
| `T_prime`, `q_pprime`, `qdot_ppprime` | $T'$, $q''$, $\dot{q}'''$ |
| `T_prime_1`, `T_1_prime` | $T'_ {1}$, $T_{1'}$ |

## Differences

`Delta_` in front of a name is the change in it. Lowercase `delta` is the letter, as any Greek name is.

```python
%%kilojoule
#= Delta_T = T_2 - T_1
#= Delta_KE = m*(Vel_2**2 - Vel_1**2)/2
#= delta_t = 5*x/sqrt(Re_x)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Delta{}T &=  T_{2} - T_{1} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \Delta{}\mathrm{KE} &= \frac{  m  \cdot  \left(  {\mathrm{Vel}_{2}}^{2} - {\mathrm{Vel}_{1}}^{2}  \right)  }{ 2 }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \delta_{t} &= \frac{  5  \cdot  x  }{ \sqrt{Re_{x}} }
> \end{aligned}
> $$
<!-- kj:end -->

A capital delta with a subscript, $\Delta_{x}$, is `Delta__x`.

## Words and groups

A name of more than one letter is a word, and is set upright, as `COP` and `Vol` are. The dimensionless groups (`Re`, `Nu`, `Pr`, `Bi`, `Fo`, `Gr`, `Ra` and the rest) stay in italics, as textbooks set them, and so do the letter pairs that are two subscripts side by side (`fg`, `xy`).

```python
%%kilojoule
#= COP_HP = Q_H/W_net
#= Re_D = rho*Vel*D/mu
#= h_fg = h_g - h_f
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{COP}_{\mathrm{HP}} &= \frac{ Q_{H} }{ W_{\mathrm{net}} }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{D} &= \frac{   \rho  \cdot  \mathrm{Vel}   \cdot  D  }{ \mu }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{fg} &=  h_{g} - h_{f} 
> \end{aligned}
> $$
<!-- kj:end -->

## Joined parts

`to` and `equals` between two parts join them in place of a comma:

```python
%%kilojoule
#= Q_1_to_2 = m*(u_2 - u_1) + W_1_to_2
#= q_x = -k*A*dTdx
#= T_x_equals_0 = T_s
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   Q_{1\to{}2} &=  m  \cdot  \left(  u_{2} - u_{1}  \right)  + W_{1\to{}2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{x} &=   -k  \cdot  A   \cdot  {\frac{dT}{dx}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{x=0} &= T_{s}
> \end{aligned}
> $$
<!-- kj:end -->

A few names come with their own symbol: `dTdx`, `dTdy`, `dTdz`, `dTdr` and `dTdtheta` are derivatives written as fractions, and `effectiveness` is $\varepsilon$.

## Table entries

A column of the [states table](tables.md) is indexed by the state, and the state is its subscript. A process's two states are joined by an arrow.

<!-- kj:setup
T[1], T[2] = Quantity(300, "K"), Quantity(450, "K")
p[1], p[2] = Quantity(100, "kPa"), Quantity(800, "kPa")
-->

```python
%%kilojoule
#= specific_work[1, 2] = specific_enthalpy[1] - specific_enthalpy[2]
#= eta_c = (specific_enthalpy['2s'] - specific_enthalpy[1])/(specific_enthalpy[2] - specific_enthalpy[1])
r_p = pressure[2]/pressure[1]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {w}_{ 1\to{}2 } &=  {h}_{ 1 } - {h}_{ 2 } 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \eta_{c} &= \frac{  {h}_{ {2s} } - {h}_{ 1 }  }{  {h}_{ 2 } - {h}_{ 1 }  }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r_{p} &=  \frac{ {p}_{ 2 } }{ {p}_{ 1 } } \\
>     &= \frac{ 800\ \mathrm{kPa} }{ 100\ \mathrm{kPa} } \\
>     &= 8.0
> \end{aligned}
> $$
<!-- kj:end -->

## Functions and lookups

A function is shown as mathematics writes it: a root sign for `sqrt`, $\ln$ for `log` and `ln`, a fraction for a division. A property lookup is shown as the property with its substance under it and the state it was asked for in parentheses.

```python
%%kilojoule
#= Vel_2 = sqrt(2*(h_1 - h_2))
#= s_2 - s_1 = c_p*ln(T_2/T_1) - R*ln(p_2/p_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{Vel}_{2} &= \sqrt{ 2  \cdot  \left(  h_{1} - h_{2}  \right) }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>    s_{2} - s_{1}  &=   c_{p}  \cdot  \mathrm{ ln }\left( \frac{ T_{2} }{ T_{1} } \right)  -  R  \cdot  \mathrm{ ln }\left( \frac{ p_{2} }{ p_{1} } \right)  
> \end{aligned}
> $$
<!-- kj:end -->

## A symbol of your own

When the rules don't give the symbol you want, name it. `names=` in `kj.setup()` takes a name and its LaTeX:

```python
kj.setup("thermo", T="degC", quiet=True, names={"eff": r"\varepsilon", "NTU": r"\mathit{NTU}"})
```

```python
%%kilojoule
#= eff = 1 - exp(-NTU)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \varepsilon &=  1 - \mathrm{ exp }\left( -\mathit{NTU} \right) 
> \end{aligned}
> $$
<!-- kj:end -->

- **In a cell,** `kj.set_latex({"eff": r"\varepsilon"})` does the same from that cell on, until `kj.setup()` runs again.
- **For every notebook,** put the names under `[names]` in your own `kilojoule.toml`, or in a course's profile ([Settings files](settings.md)).
- **For one equation,** a marker can replace its whole symbolic form: `#[tex.symbolic="..."]` ([Raw LaTeX](equations.md#raw-latex)).
- **By pattern.** `kj.set_latex({...}, pre=True)` and `post=True` take regular expressions, applied to a name before it's read and to its LaTeX after. The `"fluids"` preset uses these to show `Density` as $\rho$ and `dudx` as a derivative.

## Names to take care with

- **The table's columns.** `from kilojoule.symbols import *` binds `T`, `p`, `v`, `u`, `h`, `s`, `x`, `m` and the other columns of the states table. Assigning to one, as in `h = Quantity(25, "W/m^2/K")`, makes it your variable from then on. The column is still there as `kj.specific_enthalpy`, and as `kj.states.columns["h"]`.
- **Python's own words.** `lambda`, `in`, `is`, `as`, `del` and `pass` can't be names. `lamda` is the Greek letter, and a subscript such as `T_in` is fine.
- **A name can say what kind of quantity it is.** For a name with no value yet, kiloJoule reads its likely units from its spelling: `T_3` is a temperature. The list of unknowns at the end of a cell says what it took ([Names with no value yet](calculations.md#names-with-no-value-yet)).

## From here

- [Calculations with `%%kilojoule`](calculations.md): what a cell shows.
- [Equations and text](equations.md): equations shown, checked and labeled.
- [Styles by role](styles.md): how unknowns and found values are marked.
