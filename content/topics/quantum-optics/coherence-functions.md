# Coherence Functions

## Field correlations

Interfering a field with a delayed copy measures temporal coherence through fringe visibility.

## Classical coherence

The **degree of first-order coherence** is:

$$
g^{(1)}(\tau) = \frac{\langle E^*(t)\,E(t+\tau)\rangle}{\langle |E(t)|^2\rangle}
$$

Think of it as the field's autocorrelation. $|g^{(1)}(\tau)| = 1$ means perfect memory -- the field at time $t+\tau$ is perfectly predictable from the field at $t$. A monochromatic source achieves this for all $\tau$. A thermal source with spectral width $\Delta\nu$ loses memory on a timescale $\tau_c \sim 1/\Delta\nu$ -- the **coherence time**.

**Temporal coherence** = how well the field correlates with itself at different times (same point in space). **Spatial coherence** = correlations between different spatial points at the same time. The **Wiener-Khintchine theorem** connects $g^{(1)}(\tau)$ to the power spectrum through a Fourier transform: narrow linewidth means long coherence, broad spectrum means short coherence.

## Quantum coherence functions

In quantum optics, the field is an operator, and we need **normal ordering** (creation operators left, annihilation operators right):

$$
G^{(1)}(\mathbf{r}_1, t_1; \mathbf{r}_2, t_2) = \langle\hat{E}^{(-)}(\mathbf{r}_1, t_1)\,\hat{E}^{(+)}(\mathbf{r}_2, t_2)\rangle
$$

For a single, perfectly monochromatic mode, $\hat a(t+\tau)=\hat a(t)e^{-i\omega\tau}$. Divide the correlation by the mean intensity and the photon number cancels,

$$
g^{(1)}(\tau)
=\frac{\langle\hat a^\dag(t)\hat a(t+\tau)\rangle}{\langle \hat n\rangle}
=e^{-i\omega\tau}.
$$

This holds for **any** state of that ideal mode with nonzero mean intensity, including a number state and a thermal state. A thermal source with a spread of frequencies loses coherence as their phases drift apart. To distinguish different photon statistics at the same spectrum, count [pairs of clicks](./higher-order-coherence).

## Young's interference with quantum fields

Young's double slit illustrates first-order coherence perfectly. Two pinholes sample the field, and the intensity on the observation screen is:

$$
I(\mathbf{r}) \propto G^{(1)}(\mathbf{r}_1, \mathbf{r}_1) + G^{(1)}(\mathbf{r}_2, \mathbf{r}_2) + 2\operatorname{Re}[G^{(1)}(\mathbf{r}_1, \mathbf{r}_2)\,e^{i\phi}]
$$

Let $I_1$ and $I_2$ be the intensities with each slit open alone. The interference term swings between $\pm 2\sqrt{I_1 I_2}|g^{(1)}|$ as the phase varies. The **visibility** is therefore

$$
\mathcal V=\frac{I_\mathrm{max}-I_\mathrm{min}}{I_\mathrm{max}+I_\mathrm{min}}
=\frac{2\sqrt{I_1 I_2}}{I_1+I_2}|g^{(1)}|.
$$

With equal intensities, visibility directly measures $|g^{(1)}|$. If one slit delivers four times the intensity of the other, even perfect coherence gives a visibility of only 0.8.

And yes, single photons produce interference fringes too -- detected one at a time, they build up the pattern statistically. Each photon interferes with itself.

## Photodetection theory

The probability of detecting a photon at $(\mathbf{r}, t)$ is proportional to $G^{(1)}(\mathbf{r}, t; \mathbf{r}, t)$ -- which is why normal ordering matters. If you naively computed $\langle\hat{E}^2\rangle$ without normal ordering, the vacuum would give a nonzero detection probability. Normal ordering ensures that "no photons" means "no clicks."

Set both components of $\alpha$ to zero below. The Wigner function still has a finite width, yet the mean photon count vanishes. Now compare $\alpha=2$ with $\alpha=2i$. The peak rotates a quarter turn, but both states give $\langle\hat n\rangle=4$. A direct count cannot tell those phases apart. Interference with a reference field can.

[[simulation wigner-coherent]]

## Key results

* $g^{(1)}(\tau)$ measures how well the field remembers its own past -- it governs interference fringe visibility.
* The Wiener-Khintchine theorem ties time-domain coherence to spectral purity: narrow linewidth means long memory.
* First-order coherence can't distinguish quantum from classical light. The real quantum signatures show up at higher orders.

## Questions

1. A broadband thermal source and a narrow-linewidth laser both have $|g^{(1)}(0)|=1$. How do their coherence times compare?
2. Single photons make fringes in Young's experiment. How does a single particle "go through both slits"?

## Challenge

Write a Python script that models $g^{(1)}(\tau)$ for two source types: (a) a Lorentzian lineshape ($g^{(1)}(\tau) = e^{-\gamma|\tau|/2}$) and (b) a Gaussian lineshape ($g^{(1)}(\tau) = e^{-(\Delta\omega)^2\tau^2/2}$). Compute the power spectral density for each via FFT (verifying the Wiener-Khintchine theorem). Calculate the coherence length $l_c = c\tau_c$ for a source with $\Delta\nu = 1$ MHz at $\lambda = 633$ nm.
