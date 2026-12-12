# Higher-Order Coherence

## Photon correlations

Photon coincidences distinguish bunching from antibunching even when sources share the same first-order coherence.

## $g^{(2)}(0)$: photon correlations at zero delay

$$
g^{(2)}(0) = \frac{\langle\hat{a}^\dag\hat{a}^\dag\hat{a}\hat{a}\rangle}{\langle\hat{a}^\dag\hat{a}\rangle^2}
$$

For a single mode with nonzero mean intensity, the zero-delay correlation measures the relative rate of coincidences.

| Source | $g^{(2)}(0)$ | Character |
|---|---|---|
| Coherent light | $1$ | Poissonian |
| Thermal light | $2$ | Super-Poissonian (bunched) |
| Number state $\Ket{n}$ | $1 - 1/n$ | Sub-Poissonian |
| Single photon $\Ket{1}$ | $0$ | Perfectly anti-bunched |

For a classical random intensity, $\langle I^2\rangle\ge\langle I\rangle^2$. A value $g^{(2)}(0)<1$ rules out that model.

## The Hanbury Brown-Twiss experiment

A Hanbury Brown–Twiss measurement records coincidences as a function of delay. For stationary, polarized thermal light with Gaussian field statistics, the Siegert relation gives

$$
g^{(2)}(\tau) = 1 + |g^{(1)}(\tau)|^2
$$

This initially seemed to imply photons "attract" each other. They don't. Bunching comes from bosonic statistics -- identical particles conspiring to favor joint detection, not from any photon-photon force.

## Antibunching: the quantum star

**Antibunching** means that coincidences are less likely at zero delay than at some finite delay. Single-emitter fluorescence provides an example.

After emitting a photon, a two-level atom must be excited again before it can emit another. An ideal single emitter therefore has $g^{(2)}(0)=0$.

## The Mandel Q parameter

The **Mandel Q parameter** links photon statistics to $g^{(2)}(0)$:

$$
Q = \frac{\langle(\Delta n)^2\rangle - \langle n\rangle}{\langle n\rangle} = \langle n\rangle(g^{(2)}(0) - 1)
$$

$Q = 0$ for coherent light, $Q > 0$ for classical (super-Poissonian) light, $Q < 0$ for non-classical (sub-Poissonian) light. Number states have $Q = -1$ -- the minimum possible.

## Higher-order correlations

The hierarchy extends to any order:

$$
g^{(n)}(0) = \frac{\langle(\hat{a}^\dag)^n\hat{a}^n\rangle}{\langle\hat{a}^\dag\hat{a}\rangle^n}
$$

For a single thermal mode, $g^{(n)}(0) = n!$, while for coherent light, $g^{(n)}(0) = 1$ for all $n$. These provide increasingly stringent tests of non-classicality.

## Key results

* Coherent light has $g^{(2)}(0)=1$ and a single thermal mode has $g^{(2)}(0)=2$. Neither value uniquely identifies the state.
* Any measurement giving $g^{(2)}(0) < 1$ is direct proof that quantum mechanics is needed.
* Bunching is bosonic statistics, not photon-photon attraction. Antibunching is a single emitter that can't fire twice in a row.

## Questions

1. A single two-level atom emits fluorescence with $g^{(2)}(0) = 0$. Why can't it emit two photons at once, and what does this tell you about the statistics right after a detection event?
2. The Mandel Q parameter is zero for coherent, positive for thermal, and $-1$ for number states. Interpret the sign: are the photon arrivals more or less "regular" than random Poissonian events?

## Challenge

Write a Python script that simulates the HBT experiment numerically. Generate thermal light as a sum of random-phase emitters, split it at a beam splitter, and compute the coincidence rate $g^{(2)}(\tau)$ as a function of delay. Verify $g^{(2)}(0) \approx 2$ and $g^{(2)}(\tau) \to 1$ for $\tau \gg \tau_c$. Then repeat for a coherent source (fixed phase) and confirm $g^{(2)}(\tau) = 1$ everywhere.
