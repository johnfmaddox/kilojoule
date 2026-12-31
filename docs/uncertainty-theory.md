---
title: How uncertainty is calculated
updated: 2026-12-31
---

# How uncertainty is calculated

This page states the method behind [Uncertainty](uncertainty.md): the equations, the algorithms and their constants as kiloJoule implements them, the published methods they follow, where they depart from those, and how they were checked. It's written to be checked. Each rule has its equation, each equation has its source or a short derivation, and the examples are run when the page is built, so the numbers in them are kiloJoule's own.

It describes kiloJoule 0.7. The code is in `kilojoule/_uncertainty`, and its tests are in `tests/test_uncertainty.py`. What draws it on plots is `kilojoule/_error_bars.py`. Numbers in square brackets are the [references](#references) at the end.

> [!note] In brief
>
> - kiloJoule applies the **law of propagation of uncertainty** of the GUM [1], a first-order Taylor series, to every calculation.
> - **Correlation** is kept by carrying, with each value, its signed change with each independent cause of uncertainty ([1], F.1.2.3 and F.1.2.4). No covariance matrix is formed.
> - **Arithmetic** uses the exact first-order rules. **Everything else** uses the numerical form of the same law ([1], 5.1.3, Note 2), known in engineering as sequential perturbation [6, 7, 9]: each input is raised and lowered by its uncertainty.
> - **Unknowns found by the solver** follow the rule for implicit measurement models ([3], 6.3).
> - **A ± is an expanded uncertainty**, 1.96 times a standard uncertainty: the interval that holds 95 % of a normal distribution. Every input's is brought to that before it's used, so a result's is one too ([Section 3](#what-the--then-means)).
> - Where it's asked for, **Monte Carlo** propagates distributions instead [2]: normal ones, with each ± taken as a 95 % interval ([Section 12](#12-monte-carlo)).

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
import numpy as np
kj.setup("heat transfer", T="degC", uncertainty={"check": "off"}, quiet=True)
-->

| Calculation | Method | Section |
| --- | --- | --- |
| `+`, `-`, `*`, `/`, `**`, unit conversions, signs, indexing | exact first-order rules | [4](#4-arithmetic) |
| `@`, sums over indices, traces | exact first-order rule of a product | [4](#4-arithmetic) |
| numpy's functions, special functions, formulas, `kj.propagate` | sequential perturbation | [5](#5-sequential-perturbation) |
| property lookups | perturbation of the inputs, and the source's stated uncertainty | [6](#6-property-values) |
| unknowns the solver finds | implicit-model rule | [7](#7-unknowns-the-solver-finds) |
| `kj.at`, `kj.d`, `kj.grad` and the other operators, `kj.Integral` | first-order rules applied to functions | [8](#8-functions-of-a-variable) |
| solutions of differential equations | perturbation: the equations are solved again | [9](#9-differential-equations) |
| `kj.inv`, `kj.det`, `np.linalg` | sequential perturbation | [10](#10-matrices) |

## 1. The law of propagation

A result $y$ is calculated from input values $x_1, \ldots, x_N$ by a function $f$, and each input has a standard uncertainty $u(x_i)$. Expanding $f$ in a Taylor series about the inputs and keeping the first-order terms gives the combined standard uncertainty of $y$ ([1], Equation (10)):

$$
u_c^2(y) = \sum_{i=1}^{N} \left( \frac{\partial f}{\partial x_i} \right)^2 u^2(x_i) \tag{1}
$$

when the inputs are independent, and ([1], Equation (13))

$$
u_c^2(y) = \sum_{i=1}^{N} \sum_{j=1}^{N} \frac{\partial f}{\partial x_i} \frac{\partial f}{\partial x_j} u(x_i, x_j) \tag{2}
$$

when they aren't, where $u(x_i, x_j)$ is the covariance of $x_i$ and $x_j$ and $u(x_i, x_i) = u^2(x_i)$. The GUM calls these the law of propagation of uncertainty. Kline and McClintock [5] gave Equation (1) for the uncertainty intervals of single-sample engineering experiments, and Ku [8] reviews its derivation and its limits.

Equation (1) is exact when $f$ is linear in its inputs. Otherwise it's an approximation that is good when $f$ is close to linear over the range of each input's uncertainty ([1], 5.1.2; [2], 5.8.1). [Section 13](#13-assumptions-and-limits) says what that leaves out.

## 2. Causes and signed changes

### What is stored

kiloJoule doesn't store $u(x)$ with a value. It stores how the value changes with each *cause* of uncertainty. A cause $q_l$ is one independent source of uncertainty, with a standard uncertainty $u(q_l)$:

- a number typed with so many digits, or given with an uncertainty: one cause for each such number;
- each element of an array made from a list of numbers: one cause for each element;
- one kind of property of one substance, such as the viscosity of water: one cause for every value of it ([Section 6](#6-property-values)).
- values given with their covariance: as many causes as the covariance has independent parts ([Section 3](#3-where-an-inputs-uncertainty-comes-from)).

For a value $x$ and a cause $q_l$, the *signed change* is

$$
\delta_l x = \frac{\partial x}{\partial q_l} u(q_l) \tag{3}
$$

in the units of $x$. It is the amount $x$ changes, with its sign, when the cause is raised by its standard uncertainty, to first order. kiloJoule keeps $k$ times this, with the $k$ of [Section 3](#what-the--then-means), so the sums below give a ± directly. A typed number has one signed change, its own uncertainty. A calculated value has one for each cause it depends on. The value itself is kept as the plain floating-point number it always was, so every calculation gives the same number with uncertainties followed or not.

The uncertainty of a value, and the covariance of two values, follow from their signed changes:

$$
u^2(x) = \sum_l \left( \delta_l x \right)^2 \tag{4}
$$

$$
u(x_i, x_j) = \sum_l \delta_l x_i \ \delta_l x_j \tag{5}
$$

These are Equations (F.1) and (F.2) of the GUM, which gives them for input quantities that depend on a common set of uncorrelated variables ([1], F.1.2.3).

### How it propagates

For $y = f(x_1, \ldots, x_N)$ the chain rule gives the result's signed change with each cause:

$$
\delta_l y = \sum_{i=1}^{N} \frac{\partial f}{\partial x_i} \delta_l x_i \tag{6}
$$

Every rule on this page is a way of evaluating Equation (6). With Equation (4) it reproduces the law of propagation for correlated inputs, Equation (2), exactly:

$$
u^2(y) = \sum_l \left( \sum_i \frac{\partial f}{\partial x_i} \delta_l x_i \right)^2 = \sum_i \sum_j \frac{\partial f}{\partial x_i} \frac{\partial f}{\partial x_j} \sum_l \delta_l x_i \ \delta_l x_j = \sum_i \sum_j \frac{\partial f}{\partial x_i} \frac{\partial f}{\partial x_j} u(x_i, x_j)
$$

In matrix terms, if $S_x$ has a row for each input and a column for each cause, holding $\delta_l x_i$, then the covariance matrix of the inputs is $U_x = S_x S_x^{\top}$, and Equation (6) is $S_y = C S_x$ with $C$ the matrix of sensitivity coefficients. The covariance matrix of the results, $U_y = S_y S_y^{\top} = C U_x C^{\top}$, is Expression (3) of [3]. kiloJoule carries the factor $S$ and never forms $U$.

This is the approach the GUM describes in F.1.2.4: correlations between input quantities need no covariances when the quantities they have in common are made independent inputs themselves. It's also how other software carries correlated uncertainties: Hall's "uncertain numbers" keep a component of uncertainty for each influence [10], and the `uncertainties` package keeps a value's derivatives with respect to independent variables, found by automatic differentiation [11, 12].

### What follows from it

A difference of a value with itself has no uncertainty, since the signed changes cancel: $\delta_l (x - x) = \delta_l x - \delta_l x = 0$. Values that share a cause add linearly in that cause, and values that don't add in quadrature. The GUM's example of ten 1 kΩ resistors in series, each calibrated against the same standard with a standard uncertainty of 100 mΩ ([1], 5.2.2, Note 1), gives 1 Ω for the sum. Ten resistors with independent uncertainties of the same size give 0.32 Ω:

```python
R_s = Quantity(1000.0, "ohm", uncertainty=0.1)             # the standard
same_standard = sum(1.0*R_s for _ in range(10))            # ten values that share its cause
independent = sum(Quantity(1000.0, "ohm", uncertainty=0.1) for _ in range(10))
print(same_standard.uncertainty, "|", independent.uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 1 Ω | 0.31623 Ω
> ```
<!-- kj:end -->

Two values share a cause only when one was calculated from the other, or both from a third, or when both are the same kind of property of the same substance. Two numbers entered separately are independent causes, even when they come from one instrument. A correlation of that kind has to be written into the calculation, as the GUM recommends ([1], 5.2.4): enter the common quantity once, and calculate both values from it.

### Arrays

An array made from a list of numbers has an independent cause for each element. kiloJoule stores this as one array of changes with, for each element of a calculated array, the index of the element it depends on, so that `x[1:] - x[:-1]` knows which elements its neighbors share. A cause that all elements depend on (a scalar multiplied into the array) is stored as an array of signed changes, one for each element.

Two limits keep this small. When a vector or a matrix is put together from more than 300 separately uncertain values, their causes are replaced by one array of independent element causes, and what those elements shared with the original values is no longer known. A cause's net change smaller than $10^{-9}$ of the terms it's the sum of is taken as rounding and dropped, so that `(x + y) - x` has none of the uncertainty of `x`.

## 3. Where an input's uncertainty comes from

Equation (1) is written for standard uncertainties. kiloJoule carries expanded ones, $U = k\thinspace u$ with $k = 1.96$, and the equations hold for them unchanged, since $k$ is the same for every cause ([What the ± then means](#what-the--then-means)). In what follows $u(q_l)$ is the ± of a cause. kiloJoule makes no Type A or Type B evaluation of its own ([1], 4.2 and 4.3), with two exceptions: the digits of a typed number, and the coefficients of a fit.

### Given

`Quantity(2.5, "m", uncertainty=0.02)`, `uncertainty="5 %"`, `"12.70 ± 0.05 mm"` and `x.plus_minus(u)` state the ± directly. `standard_uncertainty=`, and `plus_minus(u, standard=True)`, state a standard uncertainty, which is multiplied by $k$. Digits in parentheses, `"12.70(5) mm"`, state one too, in units of the last digit of the value ([1], 7.2.2). The standard deviation of a number of the `uncertainties` package or of Pint's `Measurement` is multiplied by $k$ as well. A percentage is taken of the absolute value of the number. For an array, one uncertainty applies to every element, or one is given for each. Either way each element is an independent cause.

### Typed digits

A number written out in `Quantity(...)` with a decimal point, and with no uncertainty given, is assigned

$$
u = k\thinspace\frac{10^{p}}{\sqrt{12}} = 0.57 \times 10^{p} \tag{7}
$$

where $p$ is the decimal place of its last digit as typed: $10^{p}$ is 0.01 for `2.50`, 1 for `300.`, 100 for `1.5e3`. A value known only to have been rounded lies within half a unit of its last digit, equally likely anywhere there. The standard uncertainty of that rectangular distribution, a unit wide, is $10^{p}/\sqrt{12}$ ([1], 4.3.7 and F.2.2.1). A number written without a decimal point is exact. The digits are read from the source text of the call, since `2.50` and `2.5` are the same floating-point number. Where the text isn't available, the digits are those Python writes the number with, which has no trailing zeros.

This says how a number was written and not how it was obtained, so it's a convention and not an evaluation of a measurement. A result that depends on it should be given its uncertainties explicitly. The setting `uncertainty.typed` changes the convention: `"last digit"` is one unit, a more cautious reading; `"half digit"` is half a unit, the bound on rounding; and `"exact"` turns it off. Those two are used as the ± as they stand.

### Given with a covariance

`kj.correlated` takes values with their covariance matrix, such as the coefficients of a fit. That's of standard uncertainties, so $U$ is $k^2$ times it. It gives the values signed changes that reproduce $U$. With $R$ the correlation matrix and $D$ the diagonal matrix of the uncertainties, $U = D R D$, and the eigendecomposition $R = V \Lambda V^{\top}$ gives

$$
S = D V \Lambda^{1/2}, \qquad S S^{\top} = U \tag{7a}
$$

Each column of $S$ is a new independent cause, and row $i$ holds the signed changes of value $i$ (Equation (3)). By Equation (5) the values then have exactly the covariance $U$, and everything calculated from them carries it. A matrix with a negative eigenvalue is refused: no set of values has it. Columns whose eigenvalue is zero are dropped, so values that are perfectly correlated share one cause.

A `kj.Calibration` is a function $y = g(x; c)$ of a reading $x$ and coefficients $c$ whose signed changes are given this way, or one by one. Every value it gives is calculated from the same $c$ by the rules of Sections 4 and 5, so two values share the coefficients' causes, with their signs. A fitted calibration takes the coefficients' covariance from the least-squares fit ([16], chapter 15): from the points' scatter about the fit, $s^2 (A^{\top} A)^{-1}$ for a model that is linear in the coefficients, with $A$ the design matrix and $s^2$ the sum of squared residuals over the degrees of freedom; or, when each point's uncertainty $\sigma_k$ is given, $(A^{\top} W A)^{-1}$ with $W$ the diagonal matrix of $1/\sigma_k^2$. For a function of the user's own, $A$ is the Jacobian at the solution. A $\sigma_k$ is a ±, like every uncertainty given, so the second matrix is $U$ as it stands. The first is of standard uncertainties, estimated from few points, so its factor isn't 1.96 but Student's $t$ for the fit's degrees of freedom ([1], G.3.2): $U = t^2 s^2 (A^{\top} A)^{-1}$, with $t = 2.26$ for a line through 11 points. The GUM's example H.3 is such a fit, and kiloJoule reproduces its standard uncertainties ([Section 14](#14-verification)).

### Property sources

A value from a property object has the uncertainty its source states for that property at that state. Where the source states none, kiloJoule uses an estimate of its own, and marks it as an estimate in the value's budget and in `kj.Sources()`. [Section 6](#6-property-values) gives the model, and [Uncertainty data](uncertainty-data.md) lists every figure and where it was read.

### Correlations

A correlation in the formula library is a fit to measurements. A value $y = f(x)$ it gives has the uncertainty of its arguments, by Sections 4 and 5, and a cause of its own:

$$
\delta_f y = r_f(x) \ y \tag{7b}
$$

where $r_f$ is the relative scatter of the data about the fit that a source states for the range $x$ is in. Laws, definitions, and exact solutions and fits to them have no such cause. The cause is one for the formula, shared by every value it gives, for the reason and with the limits that [Section 6](#what-the-model-assumes) gives for a property source: the ratio of two values of one correlation has none of it.

If the formula is asked for one of its arguments, $x$ from a known $y$, the same cause gives $x$ the change that the implicit function needs to keep $y$: $\delta_f x = -r_f \ y / (\partial f / \partial x)$. So a Reynolds number from a Nusselt number with $\mathrm{Nu} \propto \mathrm{Re}^{0.8}$ has $r_f / 0.8$. The solver's unknowns get theirs the same way (Section 7).

**One level.** Sources state the scatter in different ways. kiloJoule brings each to an interval that holds about 95 % of the data by taking the deviations as normal with zero mean, for which the mean absolute deviation is $\sqrt{2/\pi}$ of the standard deviation:

| Stated | $r_f$ |
| --- | --- |
| within $a$ | $a$, as it is |
| a fraction $P$ of the data within $a$ | $1.96 \ a / z_P$, with $z_P$ the normal quantile at $(1 + P)/2$ |
| standard deviation $s$ | $1.96 \ s$ |
| mean absolute deviation $m$ | $1.96 \sqrt{\pi/2} \ m = 2.46 \ m$ |

No $r_f$ is taken larger than 100 %. A "within" is usually a maximum or a judgment and not a quantile, so it's at least as wide as 95 % where the source means it literally.

**None stated.** Where no published figure was found, no cause is added and no estimate is made. The formula says so where it's used, and `kj.Sources()` lists it. The result's ± is then too small by an unknown amount. This differs from property sources, where an estimate is used: correlations differ too much in quality for a typical figure to mean anything.

### What the ± then means

Equation (1) holds for standard uncertainties. It also holds for a fixed multiple of them: if every input's uncertainty is $k$ times its standard uncertainty, with the same $k$, the result's is $k$ times its combined standard uncertainty ([1], E.3.3). It does not turn intervals of one level of confidence into an interval of the same level, unless the distributions are normal (the same clause).

kiloJoule uses the $k$ of the interval that holds 95 % of a normal distribution, $k = 1.96$, and brings every input to it:

| Input | As it's given | Used as |
| --- | --- | --- |
| `uncertainty=`, `±`, `sigma=` of a calibration point | a ± | as it is |
| `standard_uncertainty=`, `"12.70(5) mm"`, a covariance matrix, a `std_dev` | a standard uncertainty | times 1.96 |
| a typed number | $10^{p}/\sqrt{12}$, a standard uncertainty | times 1.96 |
| the coefficients of a fit, `#[fit]` and `kj.Calibration.fit` | standard errors | times Student's $t$ for 95 % and the fit's degrees of freedom |
| a property source's figure | mostly expanded, with a coverage factor of 2 or "95 %" | as it is; twice one that's stated as a standard deviation |
| a correlation's scatter | several ways | brought to 95 % ([above](#correlations)) |

So a result's ± is 1.96 times a combined standard uncertainty, and `x.standard_uncertainty` divides it out again. An uncertainty given as `uncertainty=` is taken at its word: a standard deviation given there is half of what it should be. The setting `uncertainty.level` changes the 95 % to another part $p$. The factor of what's converted is then $k_p$, that of the interval that holds $p$ of a normal distribution, and [Monte Carlo](#12-monte-carlo) draws each ± as that interval. The figure of a property source, or kiloJoule's estimate of one, is multiplied by $k_p/1.96$, and a correlation's scatter is brought to $p$ in place of 95 %. Where a source doesn't say what its figure is, it's taken as a 95 % interval. What's given as a ± is taken to be the interval of $p$ already.

## 4. Arithmetic

The arithmetic operators evaluate Equation (6) with the exact partial derivatives. For operands $a$ and $b$ with signed changes $\delta_l a$ and $\delta_l b$:

| Result $y$ | Signed change $\delta_l y$ |
| --- | --- |
| $a \pm b$ | $\delta_l a \pm \delta_l b$ |
| $a b$ | $b \ \delta_l a + a \ \delta_l b$ |
| $a / b$ | $\delta_l a / b - a \ \delta_l b / b^2$ |
| $a^n$, with $n$ exact | $n a^{n-1} \ \delta_l a$ |
| $a^b$ | $b a^{b-1} \ \delta_l a + a^b \ln \lvert a \rvert \ \delta_l b$ |
| $-a$ | $-\delta_l a$ |
| $\lvert a \rvert$ | $\operatorname{sgn}(a) \ \delta_l a$ |
| $a$ in other units | $c \ \delta_l a$, with $c$ the ratio of the two units |

An operand that is exact has no signed changes, and its terms are absent. Operands in different units are brought to the result's units by the same ratio $c$. A temperature's uncertainty is a temperature difference, so converting °C to K leaves it unchanged, and converting to °F multiplies it by 1.8. The in-place operators (`+=`, `*=`, `**=`) use the same rules. Indexing and slicing an array select the same elements of its signed changes.

These are the rules that automatic differentiation applies, and the results agree with the `uncertainties` package [11] to nine significant figures ([Section 14](#14-verification)).

### Products of arrays

A matrix product is linear in each operand, so its differential is ([13], chapter 8)

$$
\delta_l (A B) = (\delta_l A) B + A (\delta_l B) \tag{8}
$$

which is the product rule with the sums over rows and columns kept. The same holds for a sum over repeated indices in index notation and for a trace, and kiloJoule evaluates each by applying the operation itself to the arrays of signed changes. A term that cancels to less than $10^{-9}$ of the sum of the absolute values of its terms is set to zero.

For arrays whose elements are independent causes, Equation (8) would need a term for each element. Those go by perturbation instead ([Section 5](#5-sequential-perturbation)), an evaluation for each element.

## 5. Sequential perturbation

### The method

For anything that isn't an arithmetic operator, kiloJoule evaluates the function again. The GUM gives the numerical form of Equation (1) ([1], 5.1.3, Note 2): the term $c_i u(x_i)$ may be replaced by

$$
Z_i = \tfrac{1}{2} \left[ f(x_1, \ldots, x_i + u(x_i), \ldots, x_N) - f(x_1, \ldots, x_i - u(x_i), \ldots, x_N) \right] \tag{9}
$$

and the sensitivity coefficient by $Z_i / u(x_i)$. Moffat gives a technique for carrying out an uncertainty analysis numerically inside a data-reduction program [6], and describes it as "sequentially perturbing the inputs", each raised by its uncertainty in turn [7]. Measurement texts teach it as sequential perturbation [9]. kiloJoule uses the two-sided form, Equation (9).

With signed changes, the result's change with each cause follows from Equations (6) and (9):

$$
\delta_l y = \sum_i \frac{Z_i}{u(x_i)} \delta_l x_i \tag{10}
$$

so an input that depends on several causes is perturbed once, by its whole uncertainty, and the result is shared among its causes in proportion. Two inputs that share a cause contribute to it with their signs.

### Its error

Expanding $f$ about $x_i$ with the other inputs fixed,

$$
Z_i = \frac{\partial f}{\partial x_i} u(x_i) + \frac{1}{6} \frac{\partial^3 f}{\partial x_i^3} u^3(x_i) + \ldots \tag{11}
$$

The second-order term cancels between the two sides, so Equation (9) gives the first-order term exactly for a function that is quadratic over the interval. Raising the input alone, $f(x_i + u) - f(x_i)$, would leave a term $\tfrac{1}{2} f'' u^2$. Equation (9) differs from the exact derivative, as the `uncertainties` package finds it, by the third-order term: a fraction $\tfrac{1}{6} u^2 f''' / f'$ of the uncertainty. For $\sqrt{x}$ that is $(u/x)^2 / 8$, or 0.1 % of the uncertainty when $x$ is uncertain by 10 %.

Equation (9) is still a first-order result. The next terms of the variance, which for normal distributions are $\tfrac{1}{2} (f'')^2 u^4$ for one input ([1], 5.1.2, Note), are not in it. For $y = x^2$ at $x = 0.10 \pm 0.10$ the rule of Section 4 and Equation (9) both give 0.020, and the standard deviation of $y$ is 0.0245. (kiloJoule warns of a case like this one, as [Section 11](#where-its-a-poor-estimate) says. This page has the warning turned off.)

```python
x = Quantity(0.10, "", uncertainty=0.10)
draws = np.random.default_rng(0).normal(0.10, 0.10, 1_000_000)
print(f"rule {(x**2).uncertainty.magnitude:.4f} | perturbation {np.square(x).uncertainty.magnitude:.4f}")
print(f"Monte Carlo {np.std(draws**2):.4f} | with the second-order term {np.sqrt(4*0.1**4 + 2*0.1**4):.4f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> rule 0.0200 | perturbation 0.0200
> Monte Carlo 0.0245 | with the second-order term 0.0245
> ```
<!-- kj:end -->

### As implemented

- The perturbed evaluations run with uncertainty tracking off, and their warnings and range notes are suppressed: the value itself was already calculated and reported.
- **One side fails.** If the function raises an error or returns a value that isn't finite on one side, the change on the other side is used alone: $f(x + u) - f(x)$ or $f(x) - f(x - u)$.
- **Both sides fail.** The step is reduced to $u/10$ and then $u/100$, and the change is scaled back up by the same factor. If that fails too, the input is left out of the result's uncertainty and an `UncertaintyWarning` says so.
- **Element-by-element functions** of arrays (`np.exp`, a property lookup) are evaluated twice for each uncertain input, with all its elements moved at once.

**Other functions of arrays** (a sum, an interpolation, a matrix inverse) are perturbed by cause. For each cause, every input is moved by its own signed change, together:

$$
\delta_l y = \tfrac{1}{2} \left[ f(x + \delta_l x) - f(x - \delta_l x) \right] \tag{12}
$$

where $x$ stands for all the inputs. This is Equation (6) to first order, and it keeps the correlations between inputs. An array with an independent cause for each element takes two evaluations for each element.

**More than 1000 independent elements.** Evaluating twice for each element is then replaced by an estimate. All the elements are moved at once, each up or down at random. With $s_i = \pm 1$ independent and equally likely,

$$
Z(s) = \tfrac{1}{2} \left[ f(x + s u) - f(x - s u) \right] \approx \sum_i s_i c_i u(x_i)
$$

and its mean square is $\sum_i c_i^2 u^2(x_i)$, since the cross terms average to zero. This is Hutchinson's estimator [15]. kiloJoule averages $Z^2$ over 200 draws from a generator with a fixed seed, so a calculation gives the same result each time it's run. The variance of the estimate is at most $2/200$ of its square, so the standard error of the reported uncertainty is at most 5 %. The result's uncertainty from those elements becomes one new cause, and what it shared with the original elements is not kept. For 5000 readings, each uncertain by 0.1 m, the sum's uncertainty is $0.1 \sqrt{5000}$ m:

```python
readings = Quantity(np.ones(5000), "m", uncertainty=0.1)
print(f"sampled: {np.sum(readings).uncertainty.magnitude:.2f} m | exact: {0.1*np.sqrt(5000):.2f} m")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> sampled: 7.29 m | exact: 7.07 m
> ```
<!-- kj:end -->

### Where it's used

numpy's functions and array methods; the special functions (`kj.erf`, the Bessel functions and the others); a formula from the formula library, whichever symbol it's solved for, as one function of the values given; `kj.inv` and `kj.det`; the inputs of a property lookup; and any function wrapped in `kj.propagate`, which is how a calculation that leaves kiloJoule (another library, or code that takes `.magnitude`) gets an uncertainty.

## 6. Property values

A property value $y = P(a_1, \ldots, a_n)$ of a substance has two kinds of uncertainty.

**Its inputs'.** The lookup is perturbed in each uncertain input, as in Section 5. No property library that kiloJoule uses, CoolProp [22] included, propagates an uncertainty itself.

**Its source's.** The equation of state, correlation or table is itself uncertain. Its authors state by how much, usually as a relative uncertainty $r_g$ of each kind of property $g$ (density, heat capacity, speed of sound, viscosity, thermal conductivity, surface tension and others), often different for each phase and range of temperature and pressure.

### The model

kiloJoule treats the source's uncertainty in kind $g$ of a substance as one cause, shared by every value of that kind for that substance, at any state:

$$
\delta_g y = \sigma \ r_g(z) \ y \tag{13}
$$

where $z$ is the state and $\sigma = \pm 1$ is the sense in which $y$ varies with the kind. A derived property has a cause for each kind it's made of, with the signs of its definition. For kinematic viscosity, $\nu = \mu / \rho$, the changes are $+r_\mu \nu$ in the viscosity cause and $-r_\rho \nu$ in the density cause. Specific volume has $-r_\rho v$, thermal diffusivity $k / (\rho c_p)$ has $+r_k$, $-r_\rho$ and $-r_{c_p}$, and the Prandtl number has $+r_{c_p}$, $+r_\mu$ and $-r_k$. So $\rho v$ is exactly 1, and $\nu \rho$ has the uncertainty of $\mu$.

**Which figure.** Of the figures the source states for the kind, kiloJoule takes the one whose stated limits of temperature and pressure contain the state, preferring a figure stated for the state's phase, and a figure for the dilute gas for a vapor at or below 1 MPa. Of two that fit equally, a single figure is taken before a range of them, then the larger. If none is stated for the state, it takes the middle one of the figures that are stated, leaving out those for the critical region, and says so in the budget. A figure given in the property's own units (an emissivity to ±0.05) is used as it is.

**Enthalpy, internal energy, entropy and Gibbs energy** have an arbitrary zero, and sources state no uncertainty for them. They are integrals of the heat capacity from a reference state, so kiloJoule takes

$$
\delta_{c_p} y = r_{c_p} \ (y - y_0) \tag{14}
$$

with $r_{c_p}$ the middle of the figures the source states for heat capacity, one figure for the substance, and $y_0$ the value at the source's own zero: the equation of state's own reference state, whatever reference state the notebook uses, and 25 °C for the enthalpy and internal energy of an ideal gas, which leaves an enthalpy of formation out. A difference of two enthalpies is then uncertain by $r_{c_p}$ times the difference, wherever the zero is:

```python
water = kj.realfluid.Properties("Water")
h_1 = water.specific_enthalpy(temperature=Quantity(300, "degC"), pressure=Quantity(1000, "kPa"))
h_2 = water.specific_enthalpy(temperature=Quantity(400, "degC"), pressure=Quantity(1000, "kPa"))
print(h_1.relative_uncertainty, "|", h_2.relative_uncertainty, "|", (h_2 - h_1).relative_uncertainty)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 0.002 | 0.002 | 0.002
> ```
<!-- kj:end -->

All three are the 0.2 % that the source states for heat capacity.

**A state found from a calculated property.** A lookup such as $T(p, s)$ or $h(p, s)$ takes as an input a property the equation calculates. The equation's uncertainty in that property is an uncertainty in the state found from it. kiloJoule evaluates the lookup again with that input shifted by its own source uncertainty (Equation (13) or (14)), and the change is the result's signed change in that cause. For a saturated state given by a quality, the vapor pressure's stated uncertainty is carried the same way.

**At saturation.** Properties jump between liquid and vapor, which first-order propagation can't describe. Two rules keep a jump out of a result:

- A quality typed as 0 or 1 names a phase, so its last digit isn't taken as an uncertainty.
- For a real fluid at a temperature and a pressure, each perturbed evaluation is compared with the saturation pressure at its temperature. If it's on the other side of saturation from the state itself, it's treated as a side that fails (Section 5), and the change on the state's own side is used alone. A warning says that the two values don't fix the state.

**Estimates.** Where a source states no figure for a kind, kiloJoule's estimate is used: a round figure typical of the sources of that kind that do state one, such as 0.5 % for a density and 5 % for a viscosity from an equation of state. [Uncertainty data](uncertainty-data.md#kilojoules-estimates) lists them.

### What the model assumes

Equation (13) with one cause for each kind says that the source's relative error in a kind has the same sign, and the stated size, at every state. Two densities of water are then perfectly correlated, and the uncertainty of their ratio or difference is smaller than if they were independent. That is the right limit when a source's error varies slowly with the state, as a systematic deviation of an equation of state from the data does between neighboring states. It is too small for two states where the error has opposite signs, and the stated figures, which are given for whole regions, don't say where that is. Treating each lookup as independent would be the opposite limit, and would give an enthalpy difference the uncertainties of both enthalpies, which depend on an arbitrary zero. kiloJoule takes the correlated limit, and this page states it so that a result that rests on a small difference of property values can be judged with it in mind.

Not included: the critical region, where sources say only that uncertainties are much larger; the model error of an ideal gas or of the humid-air model; mixtures; and the molar masses and physical constants, which are taken as exact. The figures themselves were collected from the sources, their abstracts, or publications that quote them, and [Uncertainty data](uncertainty-data.md) says which for each one.

## 7. Unknowns the solver finds

The [solver](solver.md) finds unknowns $y_1, \ldots, y_m$ from equations $h(y, x) = 0$, where $x$ stands for the values the equations use. This is an implicit measurement model. By the implicit function theorem its covariance matrices satisfy ([3], 6.3.1.3, Expression (8))

$$
C_y U_y C_y^{\top} = C_x U_x C_x^{\top}
$$

with $C_y = \partial h / \partial y$ and $C_x = \partial h / \partial x$ at the solution. In signed changes the same statement is one linear system for each cause:

$$
\frac{\partial h}{\partial y} \ \delta_l y = - \delta_l h \tag{15}
$$

where $\delta_l h$ is the change of the equations' residuals with cause $l$ at fixed $y$. kiloJoule gets $\delta_l h$ by evaluating both sides of each equation at the solution with the rules of Sections 4 to 6, so anything those rules follow, a property lookup or a formula included, is followed through a solution. Since $\delta_l h = C_x \delta_l x$, Equation (15) gives $S_y = -C_y^{-1} C_x S_x$, and $U_y = S_y S_y^{\top}$ satisfies Expression (8).

As implemented:

- $\partial h / \partial y$ is found by central differences in each unknown, with a step of $10^{-6}$ of the unknown's magnitude (and at least $10^{-12}$ in the unknown's units). This is near the step that balances truncation and rounding errors for a central difference in double precision ([16], section 5.7). For a system solved as linear equations the step is the unknown's magnitude (at least 1), which is exact for a linear function and avoids rounding.
- Equation (15) is solved in the least-squares sense, which is the ordinary solution for a square system.
- The solution itself is found first, with tracking off. Its value doesn't depend on the uncertainties.
- A block of equations whose residual depends on an array with independent element causes is not followed, and its unknowns are exact.

Two equations in two unknowns, one of them nonlinear, compared with Expressions (9) and (10) of [3] evaluated directly:

```python
%%kilojoule --solve
a_1 = Quantity(3.00, "", uncertainty=0.01)
a_2 = Quantity(1.50, "", uncertainty=0.01)
w_1 = Unknown("")
w_2 = Unknown("")
w_1 + exp(w_2) == a_1
w_1 - w_2 == a_2
```

```python
C_y = np.array([[1.0, np.exp(w_2.magnitude)], [1.0, -1.0]])    # the equations' derivatives in w_1, w_2
C_x = -np.eye(2)                                               # and in a_1, a_2
C = np.linalg.solve(C_y, C_x)
U_y = C @ np.diag([0.01**2, 0.01**2]) @ C.T
u_1, u_2, u_sum = (v.uncertainty.magnitude for v in (w_1, w_2, w_1 + w_2))
print(f"kiloJoule: u(w_1) = {u_1:.6f}, u(w_2) = {u_2:.6f}, u(w_1, w_2) = {(u_sum**2 - u_1**2 - u_2**2)/2:.4e}")
print(f"JCGM 102:  u(w_1) = {np.sqrt(U_y[0, 0]):.6f}, u(w_2) = {np.sqrt(U_y[1, 1]):.6f}, u(w_1, w_2) = {U_y[0, 1]:.4e}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule: u(w_1) = 0.007119, u(w_2) = 0.006244, u(w_1, w_2) = -5.1649e-06
> JCGM 102:  u(w_1) = 0.007119, u(w_2) = 0.006244, u(w_1, w_2) = -5.1649e-06
> ```
<!-- kj:end -->

The covariance of the two unknowns is not stored. It's read here from the uncertainty of their sum, which kiloJoule gets right because both unknowns carry their signed changes with `a_1` and `a_2`.

## 8. Functions of a variable

A value that is a function of an independent variable, $f(t)$ with $t$ a `kj.Variable`, is held as an expression in $t$ with the numbers it was made from already in it. Those numbers can't be perturbed afterwards. So for each cause kiloJoule keeps the signed change as a function too:

$$
\delta_l f(t) = \frac{\partial f(t)}{\partial q_l} u(q_l) \tag{16}
$$

an expression in $t$, in the units of $f$. It's built by the rules of Section 4, which hold for expressions as they do for numbers, and by the chain rule for the elementary functions: for $g(f)$, $\delta_l g = g'(f) \ \delta_l f$.

Derivatives, values at a point and integrals then follow from Equation (16) with no further evaluation. Differentiation with respect to $t$ and with respect to $q_l$ commute for a function with continuous second derivatives, so

$$
\delta_l \left( \frac{d^n f}{d t^n} \right) = \frac{d^n}{d t^n} \left( \delta_l f \right) \tag{17}
$$

The value at a point $a$ that has an uncertainty of its own is $f(a; q)$, and its total differential has a term for each:

$$
\delta_l \left[ f(a) \right] = \delta_l f(a) + f'(a) \ \delta_l a \tag{18}
$$

For an integral, Leibniz's rule for differentiating under the integral sign [17] gives

$$
\delta_l \int_a^b f \ dt = \int_a^b \delta_l f \ dt + f(b) \ \delta_l b - f(a) \ \delta_l a \tag{19}
$$

`kj.at` is Equation (18), `kj.d` is Equation (17), and `kj.Integral` is Equation (19). The gradient, divergence, curl and Laplacian are sums of derivatives, and go by Equation (17). An integral worked out numerically uses the same quadrature for $\delta_l f$ as for $f$ (QUADPACK through SciPy [19], to a relative tolerance of $10^{-10}$). An antiderivative, `kj.Integral(f, t)`, is a function whose signed changes are the antiderivatives of those of $f$.

A function that the formula library gives (a formula with its `function_of` symbol left out) has the uncertainty of the values it was given, by Equation (12): the function is made again with each cause raised and lowered, and half the difference of the two functions is $\delta_l f(t)$.

## 9. Differential equations

The solver finds an unknown function $y(t)$ from a differential equation and its conditions,

$$
R(t, y, y', \ldots; q) = 0, \qquad B(y; q) = 0
$$

where $q$ stands for the uncertain values in them. What's wanted is $\delta_l y(t) = (\partial y(t) / \partial q_l) \ u(q_l)$, the sensitivity of the solution to each cause, scaled by its uncertainty.

kiloJoule finds it by solving again, which is sequential perturbation applied to the whole problem, and what the literature of sensitivity analysis calls the finite-difference or "brute force" method [20]:

$$
\delta_l y(t) = \tfrac{1}{2} \left[ y_l^{+}(t) - y_l^{-}(t) \right] \tag{20}
$$

where $y_l^{\pm}$ solve the problem with cause $l$ raised and lowered. The alternative, integrating the sensitivity equations along with the solution (the direct method [21]), gives the same first-order quantity.

As implemented:

- Each equation keeps the signed changes of its residual, $\delta_l R$, as expressions (Equation (16)). The perturbed problems are $R \pm \delta_l R = 0$. That is the equation with cause $l$ moved by its uncertainty, to first order in the uncertainty, and exactly when the equation is linear in the uncertain value.
- A condition $B = 0$ is moved by $\delta_l B$, found by evaluating it at the solution (Sections 4 and 8). That takes in the values it reads by name, the numbers typed in it, and the place it's at: for $y(t_1) = y_1$, $\delta_l B = y'(t_1) \ \delta_l t_1 - \delta_l y_1$.
- A cause that moves the place of a condition is raised and lowered by a hundredth of its uncertainty, and the difference is scaled up. $\delta_l B$ has the slope of the solution that was found, so it's right for a small move.
- The perturbed problems are solved numerically, whichever way the solution itself was found: integrated with LSODA [18, 19] to a relative tolerance of $10^{-10}$, with a boundary-value problem solved by shooting. Each cause takes two solutions. If that fails for a problem whose solution was found in closed form, the perturbed problems are solved in closed form too. Those of a partial differential equation are solved as it was itself, exactly or on the same grid.
- If a perturbed problem can't be solved either way, or not within `solver.time_limit`, the solution is given no uncertainty, and an `UncertaintyWarning` names the cause. The rest of the causes aren't tried.
- A difference below $10^{-9}$ of the solution's own size is rounding, and is taken as zero.
- $\delta_l y(t)$ is kept as a function of $t$, so Section 8 applies to the solution: its value at an uncertain time, its derivative and its integral have their uncertainty.
- An unknown number found along with the function (a time constant, a heat rate) gets half the difference of its two values.
- With the setting `uncertainty.slow` off, or `quick` asked for in a cell or on a line, none of this is done, and the solution is exact. The same switch leaves out the uncertainty of a function that a formula gives (Section 8).

A block cooling in air, $M c_p \ dT/dt = -UA (T - T_a)$ with $T(0) = T_i$, has the solution $T = T_a + (T_i - T_a) e^{-t/\tau}$ with $\tau = M c_p / UA$. Each part of the solved temperature's uncertainty at 10 min, against the partial derivative of the closed form times the input's uncertainty:

```python
%%kilojoule --solve
M = Quantity(2.0, "kg", uncertainty=0.1)
c_p = Quantity(0.90, "kJ/kg/K", uncertainty=0.01)
UA = Quantity(10.0, "W/K", uncertainty=0.1)
T_a = Quantity(20.0, "degC", uncertainty=0.1)
T_i = Quantity(90.0, "degC", uncertainty=0.1)
t = kj.Variable("min")
T_block = Unknown("degC", of=t)
M*c_p*kj.d(T_block)/kj.d(t) == -UA*(T_block - T_a)
T_block(Quantity(0, "min")) == T_i
T_10 = T_block(Quantity(10, "min"))
```

```python
found = {cause: size for cause, size, share, basis in T_10.uncertainty_budget()}
theta, ratio = 90.0 - 20.0, 600.0/(2.0*900.0/10.0)       # T_i - T_a in K, and t/tau
decay = np.exp(-ratio)
exact = {"M": theta*decay*ratio*0.1/2.0, "c_p": theta*decay*ratio*0.01/0.90, "UA": theta*decay*ratio*0.1/10.0,
         "T_a": (1 - decay)*0.1, "T_i": decay*0.1}
for cause in exact:
    print(f"{cause:4} solved again: {found[cause]:.4f} K | derivative: {exact[cause]:.4f} K")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> M    solved again: 0.4157 K | derivative: 0.4162 K
> c_p  solved again: 0.0925 K | derivative: 0.0925 K
> UA   solved again: 0.0833 K | derivative: 0.0832 K
> T_a  solved again: 0.0964 K | derivative: 0.0964 K
> T_i  solved again: 0.0036 K | derivative: 0.0036 K
> ```
<!-- kj:end -->

The two differ by 0.1 % for the mass, which is uncertain by 5 %: Equation (20) moves it by its whole uncertainty, as Equation (9) does.

## 10. Matrices

`kj.matrix` and `kj.vector` keep each element's signed changes, so a value that's in several elements stays one cause (Section 2). A product goes by Equation (8).

An inverse and a determinant go by perturbation, Equation (12), a pair of evaluations for each cause. To first order that is the differential of each ([13], chapter 8):

$$
\delta_l \left( A^{-1} \right) = -A^{-1} (\delta_l A) A^{-1}, \qquad \delta_l \det A = \det A \ \operatorname{tr} \left( A^{-1} \delta_l A \right) \tag{21}
$$

and the two agree to the third-order term of Equation (11). For the stiffness matrix of two springs in a row, each stiffness uncertain by 5 % and 10 %:

```python
k_1 = Quantity(2.0, "kN/mm", uncertainty=0.1)
k_2 = Quantity(1.0, "kN/mm", uncertainty=0.1)
K = kj.matrix([[k_1 + k_2, -k_2], [-k_2, k_2]])
A_inv = np.linalg.inv(K.magnitude)
changes = [-A_inv @ dA @ A_inv for dA in (np.array([[0.1, 0], [0, 0]]), np.array([[0.1, -0.1], [-0.1, 0.1]]))]
print("perturbation: ", np.round(kj.inv(K).uncertainty.magnitude, 4).tolist())
print("Equation (21):", np.round(np.sqrt(sum(change**2 for change in changes)), 4).tolist())
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> perturbation:  [[0.0251, 0.0251], [0.0251, 0.1041]]
> Equation (21): [[0.025, 0.025], [0.025, 0.1031]]
> ```
<!-- kj:end -->

A matrix equation that the solver solves, `K @ d == F`, is Section 7 with the elements of the unknown vector as the unknowns.

## 11. What's reported

**Rounding.** An uncertainty is shown rounded to two significant digits, and the value to the same decimal place: 3.125 ± 0.126 is shown as 3.13 ± 0.13. This follows the GUM, which asks for at most two significant digits of an uncertainty, with the value rounded to match ([1], 7.2.6). The setting `display.uncertainty_digits = 1` keeps one, the rule in Taylor's text ([14], section 2.2). A number that was entered keeps the digits it was entered with, and one that was typed has one digit of its uncertainty, 2.50 ± 0.06, since the second would say nothing. Halves round away from zero, in decimal arithmetic on the number as it's written. Rounding is for display only: every value is kept and used in full double precision.

**The digits when the ± isn't shown.** With `display.show` set to leave the ± out, the value is still rounded as above, so the last two digits of a calculated value are uncertain. This is one more digit than the convention of significant figures keeps.

**Correlations.** The causes of a result's uncertainty fall in two groups with no cause in common: the correlations used, and everything else. So the variance is the sum of two parts, each found by Equation (4) from its own causes,

$$
u^2(y) = u_{\mathrm{in}}^2(y) + u_{\mathrm{corr}}^2(y) \tag{22}
$$

and each part propagates by the same law with the same sensitivities, whatever the calculation. They're reported as two terms, $y \pm u_{\mathrm{in}} \pm u_{\mathrm{corr}}$, and $y$ is rounded where $u_{\mathrm{in}}$ is. The rounding is a choice of display. It keeps digits that $u_{\mathrm{corr}}$ makes uncertain, because they're determined by the inputs through the correlation as published, and a reader who repeats the calculation should get them. The second term, and not the number of digits, then says how far the value may be from a measurement. Several correlations are one term, the root of the sum of the squares of their parts, and the budget has a row for each.

**The budget.** `x.uncertainty_budget()` lists, for each cause, $\lvert \delta_l x \rvert$ and its share of the variance, $(\delta_l x)^2 / u^2(x)$. These are the terms $u_i^2(y)$ of the GUM's Equation (11a). For an array, each cause's part is the root of the sum of its squares over the elements.

### On a plot

**A point.** The uncertainties of a plotted point $(x, y)$ and the covariance $u(x, y)$ of Equation (5) define an ellipse. Each is the whole uncertainty, with both parts of Equation (22). Its conjugate diameters are the pairs of bars that describe it completely: with the bars $b_1$ and $b_2$ as vectors from the point, $b_1 b_1^{\top} + b_2 b_2^{\top}$ is the covariance matrix of $x$ and $y$. Of these pairs, kiloJoule draws the one in which a bar follows one of the two values:

$$
b_1 = \left( u(x), \ \frac{u(x, y)}{u(x)} \right), \qquad b_2 = \left( 0, \ \sqrt{u^2(y) - \frac{u^2(x, y)}{u^2(x)}} \right) \tag{23}
$$

The first is how far the point moves when $x$ changes by its uncertainty and $y$ follows, and the second is what's left in $y$ at a fixed $x$. With no covariance they're the usual level and upright bars. When $y$ depends on nothing but $x$, the second is zero. For a point whose $x$ follows $y$, the two are exchanged. The value with fewer causes is the one that's followed, since a value calculated from another has the other's causes and its own. With as many causes each, $x$ follows $y$.

The ellipse, where it's asked for, is the points $b_1 \sin\theta + b_2 \cos\theta$ from the plotted one. It reaches one uncertainty each way in $x$ and in $y$. No probability is stated for what's inside it, as none is for a ± (Section 13).

**A curve.** The band is the change of the curve at a fixed $x$. A cause that moves a point by $(\delta_l x, \delta_l y)$ moves the curve there by $\delta_l y - y'(x) \ \delta_l x$, so the band's half-width is

$$
w(x) = \sqrt{\sum_l \left( \delta_l y - y'(x) \ \delta_l x \right)^2} \tag{24}
$$

with $y'$ found from the plotted points by central differences. If $x$ doesn't increase or decrease all along the curve and $y$ does, the two are exchanged. If neither does, no band is drawn.

### Where it's a poor estimate

A first-order result says nothing of its own error, so kiloJoule carries a second number with each value: the *shift* $\beta$, how far the value is from its average with its causes raised and lowered by their uncertainties. For standard uncertainties, that's how far the mean of its distribution is from it. To second order,

$$
\beta(y) = \sum_i \frac{\partial f}{\partial x_i} \beta(x_i) + \frac{1}{2} \sum_i \sum_j \frac{\partial^2 f}{\partial x_i \partial x_j} u(x_i, x_j) \tag{25}
$$

with $u(x_i, x_i) = u^2(x_i)$ and the covariances of Equation (5). An input has none, and neither has a linear calculation of values that have none. The value itself is never changed by it.

- **Arithmetic** evaluates Equation (25) with the exact second derivatives. Terms that cancel are kept with their signs, so $x \cdot (1/x)$ has no shift, and a sum of thermal resistances whose parts each curve has the small one that's left.
- **Sequential perturbation** has the two evaluations it needs already:

$$
\tfrac{1}{2} \left[ f(x_i + u(x_i)) + f(x_i - u(x_i)) \right] - f(x_i) = \frac{1}{2} \frac{\partial^2 f}{\partial x_i^2} u^2(x_i) + \ldots \tag{26}
$$

  For a function that jumps between the two, that's half the jump, less what the slope makes up. The terms of two inputs that share a cause take two evaluations more, and are found only where the result would be in doubt without them.
- **The solver** has $F(x, y) = 0$ on average too, so with $F$'s own shift from Equation (25), the unknowns taken to change as found in Section 7,

$$
\sum_j \frac{\partial F}{\partial y_j} \beta(y_j) = -\beta(F) \tag{27}
$$

An uncertainty is in doubt where $\lvert \beta(y) \rvert \ge u(y)/3$. The reason for a third holds for any multiple of a standard uncertainty. When $y$ rises or falls all along the range of one input, the interval of $y$ is from $f(x - u)$ to $f(x + u)$, whatever part of the distribution $u$ stands for. Its half-width is $u(y)$, by Equation (9), and by Equation (26) its middle is $\beta$ from $y$. So at the limit, the ± is off to one side by a third of itself at both ends. For standard uncertainties, the standard deviation of $y$ to second order is $u(y) \sqrt{1 + 2 \beta^2/u^2(y)}$ as well, from the term of the GUM's 5.1.2 given in Section 5: 1.11 times the first-order one at a third. With several inputs, $\beta$ is the sum of their shifts, and the middle of the interval is off by less than that.

```python
rng = np.random.default_rng(2)
cases = {"x^2 at 0.10 ± 0.10": (np.square, 0.10, 0.10), "exp(x) at 1.0 ± 0.3": (np.exp, 1.0, 0.3),
         "1/x at 10 ± 1": (np.reciprocal, 10.0, 1.0), "cos(x) at 0 ± 0.1": (np.cos, 0.0, 0.1)}
for name, (function, middle, size) in cases.items():
    half = [function(middle + size), function(middle - size)]
    shift = sum(half)/2 - function(middle)
    trials = function(rng.normal(middle, size, 10**6))
    print(f"{name}: shift {shift:.4f} | Monte Carlo {trials.mean() - function(middle):.4f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> x^2 at 0.10 ± 0.10: shift 0.0100 | Monte Carlo 0.0100
> exp(x) at 1.0 ± 0.3: shift 0.1232 | Monte Carlo 0.1254
> 1/x at 10 ± 1: shift 0.0010 | Monte Carlo 0.0010
> cos(x) at 0 ± 0.1: shift -0.0050 | Monte Carlo -0.0050
> ```
<!-- kj:end -->

Where a sum's first-order changes cancel, a shift below a tenth of the largest of them is taken to cancel too. A density times the specific volume from the same source is exactly 1, but each comes with its uncertainty and no shift, and Equation (25) alone would leave a small one. The cost is that the top of a curve written as a sum, such as $VI - RI^2$, is noticed only if its inputs are uncertain by more than about 20 %.

The shift isn't known where an input could be moved to one side only, for a solution of a differential equation, and for a value of the functions, derivatives and integrals of Section 8. It isn't known then for what's calculated from those either, since a shift taken as zero could be what another one cancels with, and nothing is said of them. The exception is a function that's in doubt by its own evaluations, Equation (26), such as one that jumps.

Two cases are missed with nothing to show it: a jump that's farther away than one uncertainty, and a product of two independent values, whose second-order term $u^2(a) \ u^2(b)$ in the variance has no shift to go with it.

## 12. Monte Carlo

With `uncertainty.monte_carlo` on, or for a cell or a line that asks for it, uncertainties are found by propagating distributions, the method of the GUM's Supplement 1 [2]. The first-order changes of Section 2 are still followed, for the budget and for what this section leaves to them.

**The causes.** Each cause of Section 2 has a normal distribution, and its ± is the interval that holds the part $p$ of it, `uncertainty.level`, with as much below as above. So its standard deviation is $u(q_l)/k_p$, with

$$
k_p = \Phi^{-1} \left( \frac{1 + p}{2} \right) \tag{28}
$$

and $\Phi$ the standard normal distribution function: 1.960 for $p = 0.95$. A value given with an uncertainty is then, in trial $r$ of $M$,

$$
x^{(r)} = x + \sum_l \delta_l x \ \frac{z_l^{(r)}}{k_p} \tag{29}
$$

The $z_l^{(r)}$ aren't independent random numbers. They're the $M$ values that divide the normal distribution into equal parts, the middle of each part, in a random order of the cause's own. This is Latin hypercube sampling [25], which takes fewer trials for the same scatter. The order is fixed by the cause, so a notebook run again gives the same digits.

**A cause that isn't even.** A value can be given with two sides, $+a$ and $-b$, in place of a ±. Two numbers don't fix a distribution, and different ones give different results ([1], 4.3.8). kiloJoule assigns this one. The value is its median. The part $p$ of it is between $x - b$ and $x + a$, with as much beyond one as beyond the other, which is how a result's interval is defined below ([1], G.5.3). In between, it's a lognormal distribution measured from a lowest value, or from a highest one if $b > a$:

$$
x^{(r)} = x + \frac{a b}{a - b} \left[ \exp \left( \ln \frac{a}{b} \ \frac{z^{(r)}}{k_p} \right) - 1 \right] \tag{29a}
$$

This is $x$ at $z = 0$, $x + a$ at $z = k_p$ and $x - b$ at $z = -k_p$, and it rises with $z$ whatever $a$ and $b$ are, so those are its median and its two quantiles. As $a \to b$ it becomes Equation (29). The value is never below $x - ab/(a - b)$, and its mean is above $x$ by

$$
\frac{a b}{a - b} \left( e^{s^2/2} - 1 \right), \qquad s = \frac{1}{k_p} \ln \frac{a}{b} \tag{29b}
$$

which is 0.0013 for $+0.02$ and $-0.01$. What's stored for the cause is the change $\delta_l x = (a + b)/2$ and the ratio $a/b$, and Equation (29a) is Equation (29) with $2ab/(a^2 - b^2) \left[ \exp( \ldots ) - 1 \right]$ in place of $z_l^{(r)}/k_p$. So a value that depends on the cause to first order has its trials too, the other way round where its change is negative.

Barlow [26] gives two other shapes for the same two numbers. Two straight lines that meet at the value have a density that jumps there. A parabola through the three points turns back, within the two sides once one of them is three times the other. The lognormal does neither, and between the two sides the three differ little: for the sum of four values of $+0.02$ and $-0.01$ the interval is $-0.0211$ to $+0.0396$ with the lognormal, $-0.0218$ to $+0.0395$ with the parabola and $-0.0192$ to $+0.0415$ with the two lines. Taking the value as the most likely one in place of the median changes more: two half normal distributions joined there give $-0.0124$ to $+0.0488$.

The sides can't be added as two roots of sums of squares, the upper ones and the lower ones apart, which Barlow shows has no basis [26]. Each such value has a mean above its value (Equation 29b), and those add in proportion to their number while the widths add as the root of it: the sum of 25 of the values above is from $-0.040$ to $+0.113$, where the two roots give $-0.050$ and $+0.100$.

To first order such a value is taken as $x \pm (a + b)/2$, and a warning says so. That follows the GUM's simplest approximation for limits that aren't even about an estimate: the full width $a + b$ is kept, and the estimate is left where it is ([1], 4.3.8).

**The calculations.** Every operation is done with the values its operands have in each trial:

$$
y^{(r)} = f \left( x_1^{(r)}, \ldots, x_N^{(r)} \right) \tag{30}
$$

Trial $r$ has the same draw of a cause wherever that cause appears, so correlation is kept as it is in Section 2, and $x - x$ is exactly zero in every trial. A value that was calculated to first order gets its trials from Equation (29), with its own signed changes.

- **Functions** that work element by element are evaluated with all the trials in one array, and at three of the trials by themselves as a check. One that gives other values there, or doesn't take the array, is evaluated once for each trial.
- **The solver** solves its equations again in every trial by Newton's method, from where the first-order changes of Section 7 put the unknowns.
- **A trial with no value**, or one where the equations have no solution, is left out, and a warning says how many there were.

**The interval.** The result's interval is from the $(1 - p)/2$ quantile of its $M$ values to the $(1 + p)/2$ one, the probabilistically symmetric interval ([2], 7.7), and its uncertainty is half the width of that. The value reported is still $f$ at the inputs' values. The Supplement reports the mean of the trials. Where the middle of the interval is 0.1 of its half-width or more from the value, its two ends are written in place of a ±.

**The number of trials.** `uncertainty.trials` is 10,000. For independent random draws and a normal result, the standard deviation of one end of a 95 % interval is then

$$
\frac{1}{\varphi(k_p)} \sqrt{ \frac{(1 - p)(1 + p)}{4 M} } = 0.027 \tag{31}
$$

standard deviations of the result, or 1.4 % of the interval's half-width, with $\varphi$ the normal density. That's enough for one digit of the uncertainty, and nearly for the second. The Supplement suggests $10^6$ trials for one or two digits ([2], 7.2).

**What stays to first order.** The solution of a differential equation, which isn't solved again in each trial, and the values of functions, derivatives and integrals (Section 8). What's calculated from them does too. Such a value is known only by its signed changes, and in $-k \ dT/dx$ the trials' own values of $k$ times a slope that only changes evenly with $k$ would leave a second-order difference where the two cancel.

```python
kj.setup("heat transfer", uncertainty={"monte_carlo": True}, quiet=True)
k_p = 1.959964
x = Quantity(0.50, "", uncertainty=0.20)
for name, y, ends in (("1/x", 1/x, (1/0.7, 1/0.3)), ("exp(x)", np.exp(x), (np.exp(0.3), np.exp(0.7)))):
    low, high = (end.magnitude for end in y.interval)
    print(f"{name}: {low:.4f} to {high:.4f} | exact {ends[0]:.4f} to {ends[1]:.4f}")
a, b = Quantity(3.0, "", uncertainty=0.3), Quantity(4.0, "", uncertainty=0.4)
draw = np.random.default_rng(3).normal
trials = draw(3.0, 0.3/k_p, 10**6)/draw(4.0, 0.4/k_p, 10**6)
print("a/b: {:.4f} to {:.4f}".format(*(end.magnitude for end in (a/b).interval)),
      "| 1,000,000 trials {:.4f} to {:.4f}".format(*np.quantile(trials, [0.025, 0.975])))
kj.setup("heat transfer", T="degC", uncertainty={"check": "off", "monte_carlo": False}, quiet=True)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 1/x: 1.4287 to 3.3324 | exact 1.4286 to 3.3333
> exp(x): 1.3500 to 2.0136 | exact 1.3499 to 2.0138
> a/b: 0.6504 to 0.8623 | 1,000,000 trials 0.6507 to 0.8644
> ```
<!-- kj:end -->

## 13. Assumptions and limits

1. **First order.** Every result is a first-order estimate, unless [Monte Carlo](#12-monte-carlo) is asked for. It's exact for linear calculations and good when each function is nearly linear across its inputs' uncertainties ([2], 5.7 and 5.8). It's poor when a relative uncertainty is large (a number typed as `0.1` is 0.10 ± 0.06), near a maximum or minimum, where the first derivative vanishes and the reported uncertainty goes to zero, and across a discontinuity, such as a phase boundary in a property lookup or a correlation that changes form at a transition. Equation (9) across a jump reports half the jump, except at saturation, where Section 6 says what's done. The Monte Carlo method of [2] is the remedy, which kiloJoule has ([Section 12](#12-monte-carlo)), and the GUM recommends comparing with it where there's doubt ([2], 8.1). kiloJoule warns where it finds such a case ([Section 11](#where-its-a-poor-estimate)), which isn't every one.
2. **No shift of the value.** A curved function's mean differs from its value at the inputs' means. kiloJoule reports the value at the inputs, as the GUM's framework does.
3. **Normal distributions.** The factor of 1.96 is for a normal distribution. A result with several causes of about the same size is close to one, whatever theirs are ([1], G.2). One that a single typed number dominates isn't: 95 % of a rectangular distribution is 1.65 standard uncertainties, so its ± is too wide by a fifth. Monte Carlo gives every cause a normal one, a typed digit and an estimate of kiloJoule's own included, and one given by its two sides the lognormal of Equation (29a), which is an assumption: the two sides don't say what's between them. Degrees of freedom are used for the coefficients of a fit alone. There's no Welch-Satterthwaite formula for a result ([1], Annex G).
4. **No distinction of random and systematic uncertainties.** Engineering standards carry the two separately through a test [23, 24]. kiloJoule carries one uncertainty for each cause. What it keeps of the distinction is correlation: a cause shared by two values acts on both in the same sense, as a systematic error does.
5. **Independence of what's entered separately.** Two numbers entered separately are independent causes (Section 2).
6. **The typed-digit convention** (Section 3) takes a number as rounded and says nothing of how it was obtained. A reading good to half a degree is still typed as `25.0`.
7. **Property sources** are taken as perfectly correlated within one kind of property of one substance, at the size the source states, which is usually an expanded uncertainty (Section 6).
8. **Correlations** carry the scatter their sources state, as one cause for each formula, so the ratio of two of its values has none of it (Section 3). Most of the figures come from textbooks and reviews and not from the original papers, and some are stated for part of a correlation's range or for a group of correlations. Outside a correlation's range the figure doesn't hold, and kiloJoule uses it with its usual range warning. A correlation with another inside it, such as a friction factor in a Nusselt number, was fitted with that one in place, so counting both, as kiloJoule does when each has a figure, is a little too large. A correlation with no published figure adds nothing.
9. **What has no uncertainty.** Molar masses and physical constants; mixtures and the legacy property tables, whose values have only their inputs' uncertainty; a design the optimizer picks, which is a choice (what's calculated at it has its inputs' uncertainty); and a number with no decimal point.
10. **What isn't followed.** A calculation that takes the number out of a value (`x.magnitude`, `float(x)`) or passes it to another library, unless it's wrapped in `kj.propagate`. A block of the solver's equations with an array of independent element causes in it. A value in these cases is shown as exact, with no warning.
11. **Estimates in large arrays.** A function that isn't element by element, of more than 1000 independently uncertain elements, has an uncertainty estimated to within about 5 %, and loses what it shared with those elements (Section 5).

## 14. Verification

The test suite (`tests/test_uncertainty.py`) checks the implementation against independent results:

| What | Compared with | Agreement required |
| --- | --- | --- |
| 19 arithmetic expressions, with shared operands (`a*b/(a+b)`, `a**(b/a)`, `(a-b)*(a+b)`) | the `uncertainties` package [11], version 3.2 | $10^{-9}$ of the uncertainty |
| `sqrt`, `exp`, `log`, `sin`, `2**x`, `erf` by perturbation, inputs uncertain by 5 % to 12 % | the same package's exact derivatives | 2 % of the uncertainty, the third-order term of Equation (11) |
| values | the same calculation with tracking off | identical floating-point numbers |
| solver, one and two unknowns, with a property lookup | the same result calculated directly | $10^{-6}$ |
| `@`, `kj.inv`, `kj.det`, index notation, a matrix equation | hand formulas and perturbation of numpy's functions | $10^{-6}$ to 2 % |
| `kj.at`, `kj.d`, `kj.grad`, `kj.Integral` | the closed forms, by the rules of Section 4 | $10^{-4}$ |
| differential equations, symbolic and numeric, with an unknown found along with the function | the closed-form solution | 2 % |
| the shift of Equation (25): powers, products, functions, shared operands, one and two unknowns | the mean of a Monte Carlo evaluation, less the value (`tests/test_uncertainty_check.py`) | 10 % of the shift |
| Monte Carlo intervals: reciprocals, powers, sums, shared operands, one and two unknowns | the exact quantiles, or an independent evaluation with more trials (`tests/test_monte_carlo.py`) | 0.2 % of an end, 3 % of a ± |
| a value given by its two sides: its median, quantiles, mean and spread, and sums with others | Equation (29a) evaluated independently with 2,000,000 random draws (`tests/test_uneven_uncertainty.py`) | $10^{-5}$ for its own, 3 % of a ± for a sum |
| error bars of a point | the point's covariance matrix, by the sum in Section 11 (`tests/test_error_bars.py`) | $10^{-6}$ |
| the leaning bar of a saturated state | the slope of the saturation line there | 1 % |
| values given with a covariance | the law of propagation with that covariance, Equation (2) | $10^{-6}$ |
| a line fitted to calibration data | the GUM's example H.3: intercept, slope, scatter, and the correction at 30 °C with its standard uncertainty | every figure the GUM gives |
| `standard_uncertainty=`, a covariance, a `std_dev`, a typed number | 1.96 times the standard uncertainty, and back through `x.standard_uncertainty` | $10^{-6}$ |

The examples on this page add: the GUM's correlated-resistors example (Section 2); a Monte Carlo evaluation of a case where first order fails (Section 5); the implicit-model expressions of [3], covariance included (Section 7); the analytic sensitivities of a differential equation's solution (Section 9); and the analytic differential of a matrix inverse (Section 10).

A last comparison is the one the GUM's Supplement 1 recommends for validating a first-order result ([2], clause 8): propagating distributions by a Monte Carlo method. The efficiency of a pin fin with an adiabatic tip, $\eta = \tanh(mL)/(mL)$ with $m = \sqrt{4h/(kD)}$, with the convection coefficient uncertain by 10 %, for $10^6$ draws from normal distributions, each with 95 % of its values within the input's ±:

```python
h = Quantity(25.0, "W/m^2/K", uncertainty="10 %")
k = Quantity(180., "W/m/K", uncertainty="3 %")
D = Quantity(5.00, "mm", uncertainty=0.05)
L = Quantity(100.0, "mm", uncertainty=0.5)
mL = (np.sqrt(4*h/(k*D))*L).to("")
eta = np.tanh(mL)/mL

draw = np.random.default_rng(1).normal
m_L = np.sqrt(4*draw(25.0, 2.5/1.96, 10**6)/(draw(180., 5.4/1.96, 10**6)*draw(5e-3, 5e-5/1.96, 10**6)))
m_L = m_L*draw(0.1, 5e-4/1.96, 10**6)
trials = np.tanh(m_L)/m_L
print(f"kiloJoule:   {eta.magnitude:.4f} ± {eta.uncertainty.magnitude:.4f}")
print(f"Monte Carlo: {trials.mean():.4f} ± {1.96*trials.std():.4f}")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule:   0.7432 ± 0.0188
> Monte Carlo: 0.7433 ± 0.0188
> ```
<!-- kj:end -->

The uncertainties agree to the digits shown. The Monte Carlo mean is 0.0004 above the value at the inputs. That is the shift that item 2 of Section 13 describes, and here it's about 2 % of the uncertainty.

To run the checks: `pytest tests/test_uncertainty.py`, and `python tools/build_guides.py uncertainty-theory --check` for this page's examples.

## References

1. Joint Committee for Guides in Metrology. *Evaluation of measurement data: Guide to the expression of uncertainty in measurement.* JCGM 100:2008 (GUM 1995 with minor corrections). BIPM, 2008. [doi:10.59161/JCGM100-2008E](https://doi.org/10.59161/JCGM100-2008E)
2. Joint Committee for Guides in Metrology. *Evaluation of measurement data: Supplement 1 to the "Guide to the expression of uncertainty in measurement": Propagation of distributions using a Monte Carlo method.* JCGM 101:2008. BIPM, 2008. [doi:10.59161/JCGM101-2008](https://doi.org/10.59161/JCGM101-2008)
3. Joint Committee for Guides in Metrology. *Evaluation of measurement data: Supplement 2 to the "Guide to the expression of uncertainty in measurement": Extension to any number of output quantities.* JCGM 102:2011. BIPM, 2011. [doi:10.59161/JCGM102-2011](https://doi.org/10.59161/JCGM102-2011)
4. B. N. Taylor and C. E. Kuyatt. *Guidelines for Evaluating and Expressing the Uncertainty of NIST Measurement Results.* NIST Technical Note 1297, 1994 edition. National Institute of Standards and Technology, 1994. [doi:10.6028/NIST.TN.1297](https://doi.org/10.6028/NIST.TN.1297)
5. S. J. Kline and F. A. McClintock. "Describing uncertainties in single-sample experiments." *Mechanical Engineering* 75(1), 3-8, 1953.
6. R. J. Moffat. "Describing the uncertainties in experimental results." *Experimental Thermal and Fluid Science* 1(1), 3-17, 1988. [doi:10.1016/0894-1777(88)90043-X](https://doi.org/10.1016/0894-1777(88)90043-X)
7. R. J. Moffat. "Uncertainty analysis." *Electronics Cooling*, May 1999. <https://www.electronics-cooling.com/1999/05/uncertainty-analysis/>
8. H. H. Ku. "Notes on the use of propagation of error formulas." *Journal of Research of the National Bureau of Standards, Section C: Engineering and Instrumentation* 70C(4), 263-273, 1966. [doi:10.6028/jres.070C.025](https://doi.org/10.6028/jres.070C.025)
9. R. S. Figliola and D. E. Beasley. *Theory and Design for Mechanical Measurements*, 7th edition, international adaptation. Wiley, 2021. Chapter 5, "Errors and uncertainty analysis".
10. B. D. Hall. "Computing uncertainty with uncertain numbers." *Metrologia* 43(6), L56-L61, 2006. [doi:10.1088/0026-1394/43/6/N07](https://doi.org/10.1088/0026-1394/43/6/N07)
11. E. O. Lebigot. *Uncertainties: a Python package for calculations with uncertainties.* <https://uncertainties.readthedocs.io/>
12. A. Griewank and A. Walther. *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd edition. SIAM, 2008. [doi:10.1137/1.9780898717761](https://doi.org/10.1137/1.9780898717761)
13. J. R. Magnus and H. Neudecker. *Matrix Differential Calculus with Applications in Statistics and Econometrics*, 3rd edition. Wiley, 2019. [doi:10.1002/9781119541219](https://doi.org/10.1002/9781119541219)
14. J. R. Taylor. *An Introduction to Error Analysis: The Study of Uncertainties in Physical Measurements*, 2nd edition. University Science Books, 1997.
15. M. F. Hutchinson. "A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines." *Communications in Statistics: Simulation and Computation* 19(2), 433-450, 1990. [doi:10.1080/03610919008812866](https://doi.org/10.1080/03610919008812866)
16. W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery. *Numerical Recipes: The Art of Scientific Computing*, 3rd edition. Cambridge University Press, 2007.
17. H. Flanders. "Differentiation under the integral sign." *The American Mathematical Monthly* 80(6), 615-627, 1973. [doi:10.1080/00029890.1973.11993339](https://doi.org/10.1080/00029890.1973.11993339)
18. L. Petzold. "Automatic selection of methods for solving stiff and nonstiff systems of ordinary differential equations." *SIAM Journal on Scientific and Statistical Computing* 4(1), 136-148, 1983. [doi:10.1137/0904010](https://doi.org/10.1137/0904010)
19. P. Virtanen and others. "SciPy 1.0: fundamental algorithms for scientific computing in Python." *Nature Methods* 17, 261-272, 2020. [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
20. H. Rabitz, M. Kramer and D. Dacol. "Sensitivity analysis in chemical kinetics." *Annual Review of Physical Chemistry* 34, 419-461, 1983. [doi:10.1146/annurev.pc.34.100183.002223](https://doi.org/10.1146/annurev.pc.34.100183.002223)
21. R. P. Dickinson and R. J. Gelinas. "Sensitivity analysis of ordinary differential equation systems: a direct method." *Journal of Computational Physics* 21(2), 123-143, 1976. [doi:10.1016/0021-9991(76)90007-3](https://doi.org/10.1016/0021-9991(76)90007-3)
22. I. H. Bell, J. Wronski, S. Quoilin and V. Lemort. "Pure and pseudo-pure fluid thermophysical property evaluation and the open-source thermophysical property library CoolProp." *Industrial & Engineering Chemistry Research* 53(6), 2498-2508, 2014. [doi:10.1021/ie4033999](https://doi.org/10.1021/ie4033999)
23. American Society of Mechanical Engineers. *Test Uncertainty.* ASME PTC 19.1-2018. ASME, New York.
24. H. W. Coleman and W. G. Steele. *Experimentation, Validation, and Uncertainty Analysis for Engineers*, 4th edition. Wiley, 2018. [doi:10.1002/9781119417989](https://doi.org/10.1002/9781119417989)
25. M. D. McKay, R. J. Beckman and W. J. Conover. "A comparison of three methods for selecting values of input variables in the analysis of output from a computer code." *Technometrics* 21(2), 239-245, 1979. [doi:10.2307/1268522](https://doi.org/10.2307/1268522)
26. R. Barlow. "Asymmetric errors." In *PHYSTAT2003: Statistical Problems in Particle Physics, Astrophysics and Cosmology*, SLAC, September 2003. eConf C030908, WEMT002. [arXiv:physics/0401042](https://arxiv.org/abs/physics/0401042)
