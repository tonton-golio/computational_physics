# Phase-Space Representations

## The quadrature plane

A displacement shifts the vacuum’s Gaussian Wigner function without changing its width. Number states have rotational symmetry and can exhibit negative regions.

## The Husimi Q function

The simplest phase-space picture is the **Husimi Q function**:

$$
Q(\alpha) = \frac{1}{\pi}\langle\alpha|\hat{\rho}|\alpha\rangle
$$

The Q function is nonnegative. For a coherent state centered at $\alpha$, it is proportional to $e^{-|\beta-\alpha|^2}$ at the probe point $\beta$. For a number state with $n>0$, it is proportional to $e^{-|\beta|^2}|\beta|^{2n}$ and peaks on a circle of radius $\sqrt n$.

Change the phase of the coherent state. Its peak rotates around the origin while the number-state peak stays rotationally symmetric.

[[simulation phase-space-states]]

## The Glauber-Sudarshan P function

Since coherent states form an overcomplete basis, you can expand any density operator as:

$$
\hat{\rho} = \int d^2\alpha\,P(\alpha)\,\Ket{\alpha}\Bra{\alpha}
$$

The weight function $P(\alpha)$ is the **P function**. It satisfies $\int P(\alpha)\,d^2\alpha = 1$, so it *looks* like a probability distribution. But it doesn't have to be non-negative.

For a coherent state $\Ket{\beta}$, $P(\alpha) = \delta^2(\alpha - \beta)$: a single point in phase space. Maximally classical.

For a number state $\Ket{n}$ with $n \ge 1$, the P function involves derivatives of the delta function -- nature's way of saying you can't think of a single photon as a classical mixture of coherent states.

**This is the non-classicality test:** if $P(\alpha) \ge 0$ everywhere and is no worse than a delta function, the state is classical. If $P$ goes negative or hyper-singular, the state is genuinely quantum. That's the dividing line.

The **optical equivalence theorem** makes the P function enormously useful: for any normally ordered operator, replace operators with complex numbers, weight by $P(\alpha)$, and integrate. Just like classical statistical mechanics -- except the "probability" weights can fail to be probabilities.

## The Wigner function

The **Wigner function** gives a direct way to predict quadrature measurements. For a conjugate pair $q,p$ with $[\hat q,\hat p]=i\hbar$, it is

$$
W(q, p) = \frac{1}{2\pi\hbar}\int_{-\infty}^\infty dx\,\langle q + \tfrac{x}{2}|\hat{\rho}|q - \tfrac{x}{2}\rangle\,e^{-ipx/\hbar}
$$

Integrate over $p$ and the oscillating exponential gives $2\pi\hbar\,\delta(x)$. Only the diagonal of the density matrix remains,

$$
\int W(q,p)\,dp=\langle q|\hat\rho|q\rangle.
$$

That is a real measurement probability density, even when some contributions to the integral are negative. Those negative regions rule out a classical mixture of coherent states. A positive Wigner function alone leaves the question open. A squeezed vacuum, for instance, has a positive Gaussian Wigner function and can still beat the vacuum noise in one quadrature.

## One state, two pictures

Choose **Number** with $n=1$. The Wigner function dips below zero at the center. Switch to **Q function**. Probing the origin asks how much the state overlaps the vacuum. Since $\langle0|1\rangle=0$, you see a hole with a nonnegative ring around it. Check the photon histogram. Does anything about the count change?

Next choose **Cat** and set the real part of $\alpha$ to 2. Compare the interference stripes in the two pictures. The Q function smooths fine detail, so fringes can be hard to resolve. Both representations encode the same state.

[[simulation phase-space-explorer]]

## Key results

* A coherent state is a fuzzy dot in phase space; a number state is a ring with no angular localization -- it knows photon count but not phase.
* The P function is the classicality test: $P \ge 0$ and no worse than a delta means classical; anything else is genuinely quantum.
* A negative Wigner value signals nonclassical light. Integrating across a quadrature still yields an ordinary probability density.

## Questions

1. Thermal light has a smooth, non-negative P function ($P(\alpha) = e^{-|\alpha|^2/\bar{n}}/(\pi\bar{n})$). Why does this make thermal light "classical" even though it's noisy?
2. The Wigner function can be negative, yet marginals are always non-negative. How does this avoid producing negative probabilities for any actual measurement?

## Challenge

Reproduce the explorer's number states using dimensionless coordinates $[\hat q,\hat p]=i$ and $r^2=q^2+p^2$. With $L_n$ the Laguerre polynomial, use

$$
W_n(q,p)=\frac{(-1)^n}{\pi}L_n(2r^2)e^{-r^2}.
$$

Plot the cross-section at $p=0$ for $n=0,1,3$. Check the sign at the origin and numerically integrate over the plane. If the integral differs from one, how can you tell whether your grid is too coarse or too small?
