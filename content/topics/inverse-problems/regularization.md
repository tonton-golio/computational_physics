# Regularization

Several density profiles can fit noisy data. **Regularization** can favor smoother profiles by penalizing squared gradients.

## The Setup

We start with a linear forward problem plus noise:

$$
\mathbf{d} = \mathbf{Gm} + \boldsymbol{\eta},
$$

where $\boldsymbol{\eta}$ is measurement noise. We want to recover $\mathbf{m}$ from $\mathbf{d}$.

Small singular values of $\mathbf{G}$ amplify measurement noise in a least-squares estimate. Components in the null space are unconstrained by the data.

---

## The L-Curve: Two Forces Fighting

Before we write down any formula, let's understand what we're doing geometrically.

Suppose we try many different amounts of regularization — call it $\epsilon$ — ranging from "barely any" to "crushing." For each $\epsilon$, we solve the problem and record two numbers:

1. **Data misfit**: how well does the model explain the data? (Residual norm $\|\mathbf{d} - \mathbf{Gm}\|$)
2. **Model norm**: how wild is the model? ($\|\mathbf{m}\|$)

Plot these against each other in log-log space. You get an L-shaped curve. On one arm, the misfit is small but the model is insane (fitting noise). On the other arm, the model is simple but the misfit is huge (ignoring data). The corner of the L — where the two forces reach a compromise — that's your sweet spot.

This is the **L-curve method**, and it's pure gold. The data is screaming "fit me!" and the model norm is whispering "don't get crazy." The corner is where they shake hands.

Sweep $\epsilon$ on a logarithmic grid. The corner of the L-curve is a candidate compromise. Check the residuals against the measurement uncertainties.

---

## The Tikhonov Objective

Now the formula. We minimize:

$$
J(\mathbf{m}) = \|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2.
$$

Two terms, fighting:

* **First term**: make the model explain the data
* **Second term**: keep the model from going wild

The parameter $\epsilon$ is the referee. Small $\epsilon$: the data dominates, noise gets amplified. Large $\epsilon$: the penalty dominates, you get a boring model that ignores the data. Just right: you extract the signal and leave the noise behind.

The closed-form solution is:

$$
\hat{\mathbf{m}} = (\mathbf{G}^T\mathbf{G} + \epsilon^2\mathbf{I})^{-1}\mathbf{G}^T\mathbf{d}.
$$

That $\epsilon^2\mathbf{I}$ term is doing all the heavy lifting. Without it, $\mathbf{G}^T\mathbf{G}$ might be nearly singular and the solution explodes. With it, every eigenvalue gets pushed away from zero. The matrix becomes invertible, the solution becomes stable, and you can breathe again.

---

## Choosing $\epsilon$ in Practice

Here's the practical recipe:

* Sweep $\epsilon$ over a log-scale range (say, $10^{-4}$ to $10^{2}$)
* For each value, solve the regularized problem and record residual norm vs. model norm
* Plot the L-curve
* Pick the corner — the simplest model that still explains the data within its uncertainty

[[simulation l-curve-construction]]

[[simulation tikhonov-regularization]]

---

## Regularization strength

**Weak penalty** ($\epsilon \approx 0$). Noise in poorly constrained directions can dominate the solution.

**Intermediate penalty** (moderate $\epsilon$). Regularization suppresses unstable components at the cost of bias.

**Strong penalty** (large $\epsilon$). The penalty dominates the observations and can erase real features.

---

A penalty proportional to $\|\mathbf{m}\|^2$ corresponds to a centered isotropic Gaussian prior. Its strength $\epsilon$ controls the preference for small models.

## Questions
1. Why does an ill-conditioned matrix $\mathbf{G}$ cause direct inversion to fail catastrophically when the data contains even a small amount of noise?
2. If you sweep $\epsilon$ from very small to very large and plot the L-curve, describe qualitatively what you expect to see in the model $\hat{\mathbf{m}}$ at each extreme. What feature of the plot indicates the best compromise?
3. Why does adding $\epsilon^2\mathbf{I}$ to $\mathbf{G}^T\mathbf{G}$ stabilize the inversion? What does this operation do to the eigenvalues of the matrix?

## Challenge

Design a controlled numerical experiment to compare two regularization parameter selection methods — the L-curve corner and the discrepancy principle — on the same ill-conditioned system. Generate synthetic data with known noise level $\sigma$, apply both methods across a range of noise realizations, and measure how often each method lands within a factor of 2 of the "oracle" $\epsilon$ (the one that minimizes true model error, which you can compute because you know the truth). Under what noise conditions does the discrepancy principle outperform the L-curve, and why?
