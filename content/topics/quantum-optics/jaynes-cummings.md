# Jaynes–Cummings Model

## A two-level atom and one mode

The Jaynes–Cummings model couples a two-level atom to one quantized mode and conserves total excitation in the rotating-wave approximation.

$$
\hat{H} = \hbar\omega_c\hat{a}^\dag\hat{a} + \frac{\hbar\omega_a}{2}\hat{\sigma}_z + \hbar g(\hat{a}^\dag\hat{\sigma}_- + \hat{a}\hat{\sigma}_+)
$$

The term $\hat a^\dag\hat\sigma_-$ creates a photon as the atom de-excites. Its adjoint describes absorption.

## Why it's exactly solvable

The conserved excitation number $\hat N=\hat a^\dag\hat a+\hat\sigma_+\hat\sigma_-$ separates the ground state $\Ket{0,g}$ from independent two-dimensional subspaces spanned by $\Ket{n,e}$ and $\Ket{n+1,g}$ for $n\ge0$.

The **dressed states** are:

$$
\Ket{+, n} = \cos\theta_n\Ket{n, e} + \sin\theta_n\Ket{n+1, g}
$$
$$
\Ket{-, n} = -\sin\theta_n\Ket{n, e} + \cos\theta_n\Ket{n+1, g}
$$

Here $\tan(2\theta_n)=2g\sqrt{n+1}/\Delta$ with $\Delta=\omega_a-\omega_c$. The energy splitting is $\hbar\Omega_n=\hbar\sqrt{\Delta^2+4g^2(n+1)}$. On resonance the lowest doublet has the **vacuum Rabi splitting** $2\hbar g$.

## Rabi oscillations with a quantum twist

Start with an excited atom and $n$ photons: $\Ket{\psi(0)} = \Ket{n, e}$. At resonance ($\Delta = 0$), the atom oscillates between excited and ground:

$$
\langle\hat{\sigma}_z(t)\rangle = \cos(\Omega_n t), \qquad \Omega_n = 2g\sqrt{n+1}
$$

The $\sqrt{n+1}$ is the quantum signature. A classical field drives oscillations at a rate proportional to amplitude. A quantum field drives them at a rate proportional to $\sqrt{\text{photon number} + 1}$. The "+1" is the vacuum contribution -- even with zero photons, the atom oscillates at frequency $2g$ (vacuum Rabi oscillations).

## Collapse and revival

For an excited atom and a coherent field on resonance, the inversion is a Poisson-weighted sum of $\cos(\Omega_n t)$. At large $\bar n$, the number spread $\sqrt{\bar n}$ and local slope $\Omega^{\prime}(\bar n)\approx g/\sqrt{\bar n}$ give a frequency spread of about $g$. The early envelope is approximately $e^{-g^2t^2/2}$, so its $1/e$ collapse time is $t_c\approx\sqrt{2}/g$.

Adjacent components rephase when $\Omega^{\prime}(\bar n)t_r\approx 2\pi$. The first partial revival occurs near $t_r\approx 2\pi\sqrt{\bar n}/g$.

[[simulation jaynes-cummings-revival]]

> **Numerical check.** For $\bar n=25$, plot the inversion against $gt$. The early envelope falls to $1/e$ near $gt=1.4$. The first revival is near $gt=10\pi$.

## The dispersive regime

When the detuning is large ($|\Delta| \gg g\sqrt{n+1}$), atom and field don't exchange real excitations -- only virtual ones. The effective Hamiltonian becomes:

$$
\hat{H}_\text{disp} \approx \hbar(\omega_c + \chi\hat{\sigma}_z)\hat{a}^\dag\hat{a} + \frac{\hbar(\omega_a + \chi)}{2}\hat{\sigma}_z
$$

where $\chi = g^2/\Delta$. The cavity frequency shifts by $\pm\chi$ depending on the atomic state. By measuring this frequency shift, you can determine the atom's state without absorbing any photons -- a **quantum non-demolition** measurement. This is exactly how superconducting qubits are read out in circuit QED.

## Key results

* Each excitation doublet evolves at its own Rabi frequency.
* The spread of frequencies sets the collapse time. Their spacing sets the first revival time.
* In the dispersive limit the atomic state shifts the cavity resonance.

## Questions

1. On resonance, what are the dressed states explicitly? What does the splitting $2g\sqrt{n+1}$ tell you if you sweep a probe laser through the resonance?
2. The ratio $t_r/t_c\approx\sqrt{2}\pi\sqrt{\bar n}$ grows with photon number. How does cavity loss affect the visibility of the first revival?

## Challenge

Write a Python script that solves the Jaynes–Cummings model numerically. Construct the Hamiltonian matrix in the truncated Fock-space basis, compute $\langle\hat{\sigma}_z(t)\rangle$ for an initial coherent state $\Ket{\alpha}$ with $\bar{n} = 25$, and plot the collapse-and-revival dynamics. Add cavity decay (Lindblad term $\kappa\mathcal{D}[\hat{a}]$) using QuTiP's `mesolve` and show how the revivals die as $\kappa$ increases. Estimate the revival time for $g/2\pi = 50$ kHz and $\bar{n} = 25$.
