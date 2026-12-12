# Quantization of a Single-Mode Field

Quantizing one cavity mode as a harmonic oscillator gives discrete energies and vacuum fluctuations in both fields.

An excited atom is stationary under the isolated atomic Hamiltonian. Coupling it to the quantized field allows it to emit a photon even when the field starts in the vacuum.

## Setting up the box

Imagine a box with perfectly conducting walls at $z = 0$ and $z = L$. We'll consider a single mode -- one particular way the field can wiggle inside the box. The boundary conditions force the electric field to vanish at both walls.

The electric field takes the form:

$$
\vec{E}(z, t) = A \cdot q(t) \cdot \sin(kz) \cdot \vec{e_x}
$$

where $k = m\pi/L$ for integer $m$, and we've chosen a normalization constant:

$$
A = \sqrt{\frac{2\omega^2}{\epsilon_0 V}}
$$

Why the symbol $q(t)$? You'll see in a moment.

The magnetic field follows from Maxwell's equations ($\vec{\nabla}\times\vec{B} = \mu_0\epsilon_0\,\partial\vec{E}/\partial t$):

$$
\vec{B}(z, t) = \frac{\mu_0\epsilon_0}{k} A \cdot p(t) \cdot \cos(kz) \cdot \vec{e_y}
$$

where we've defined $p(t) = \dot{q}(t)$. The reason for these symbols is about to become obvious.

## The energy is a harmonic oscillator

For a cavity of volume $V = \sigma L$, use $\int_0^L \sin^2(m\pi z/L)\,dz = L/2$ to obtain the total field energy.

$$
H = \frac{1}{2}\omega^2 q^2(t) + \frac{1}{2}p^2(t)
$$

That's the Hamiltonian of a unit-mass harmonic oscillator. Here $q$ measures the electric field amplitude and $p$ sets the magnetic field amplitude. Both describe the whole standing wave across the cavity.

## Climbing the ladder

Now we quantize. Promote $q$ and $p$ to operators with the canonical commutation relation $[\hat{q}, \hat{p}] = i\hbar$, and define the **annihilation** and **creation** operators:

$$
\hat{a} = \frac{1}{\sqrt{2\hbar\omega}}(\omega\hat{q} + i\hat{p}), \qquad \hat{a}^\dag = \frac{1}{\sqrt{2\hbar\omega}}(\omega\hat{q} - i\hat{p})
$$

The operators obey the commutation relation

$$
[\hat{a}, \hat{a}^\dag] = 1
$$

This single equation -- $[\hat{a}, \hat{a}^\dag] = 1$ -- is the seed of everything non-classical that follows. The Hamiltonian becomes:

$$
\hat{H} = \hbar\omega\left(\hat{a}^\dag\hat{a} + \frac{1}{2}\right)
$$

The **number operator** $\hat{n} = \hat{a}^\dag\hat{a}$ counts photons. Its eigenstates $\Ket{n}$ are the energy levels of the field:

$$
E_n = \hbar\omega\left(n + \frac{1}{2}\right)
$$

The creation operator $\hat{a}^\dag$ adds one photon: $\hat{a}^\dag\Ket{n} = \sqrt{n+1}\Ket{n+1}$. The annihilation operator $\hat{a}$ removes one: $\hat{a}\Ket{n} = \sqrt{n}\Ket{n-1}$. And at the bottom of the ladder:

$$
\hat{a}\Ket{0} = 0
$$

The vacuum carries the zero-point energy $\hbar\omega/2$.

## What does one extra photon change?

The **Wigner function** below maps the two field amplitudes in scaled units. Its sign at the center records photon-number parity. Step **Photon number** through 0, 1, 2 and 3. Each added photon flips the sign at the center. The pattern stays circular because a number state has no preferred oscillation phase.

[[simulation wigner-number-state]]

How can the map take negative values? The [phase-space lesson](./phase-space-representations) shows how to integrate it to recover the probabilities of individual measurements.

## The quantized fields

In terms of ladder operators, the electric and magnetic fields become:

$$
\hat{\vec{E}}(z, t) = \sqrt{\frac{\hbar\omega}{\epsilon_0 V}}\,(\hat{a} + \hat{a}^\dag)\,\sin(kz)\,\vec{e_x}
$$

$$
\hat{\vec{B}}(z, t) = -i\frac{1}{c}\sqrt{\frac{\hbar\omega}{\epsilon_0 V}}\,(\hat{a} - \hat{a}^\dag)\,\cos(kz)\,\vec{e_y}
$$

And the time evolution is simple exponential rotation:

$$
\hat{a}(t) = \hat{a}(0)\,e^{-i\omega t}, \qquad \hat{a}^\dag(t) = \hat{a}^\dag(0)\,e^{i\omega t}
$$

## Key results

* The electromagnetic field in a cavity is mathematically identical to a harmonic oscillator. Quantizing the field *is* quantizing that oscillator.
* Photons aren't little particles flying around -- they're excitation quanta of a field mode, counted by $\hat{n} = \hat{a}^\dag\hat{a}$.
* Even with zero photons, the field carries vacuum energy $\frac{1}{2}\hbar\omega$. The vacuum is not empty.
* The commutation relation $[\hat{a}, \hat{a}^\dag] = 1$ generates the entire ladder of energy levels and everything non-classical that follows.

## Questions

1. What plays the role of "position" and "momentum" in the harmonic-oscillator analogy, and why can't you interpret them as a photon's actual position and momentum?
2. The ladder stops at the bottom ($\hat{a}\Ket{0} = 0$) but never at the top. Why?
3. If you set $[\hat{a}, \hat{a}^\dag] = 0$ (classical limit), what happens to the vacuum energy? What would that imply physically?

## Challenge

Construct the ladder operators in a basis of $N$ number states. Verify that $[\hat a,\hat a^\dag]=I-N\Ket{N-1}\Bra{N-1}$ in this truncated basis. Why must the commutator have zero trace? Compare the eigenvalues of $\hbar\omega(\hat a^\dag\hat a+I/2)$ with the exact energies.
