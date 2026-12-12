# Atom-Field Interaction

Put an excited atom in an empty cavity. If it drops to its ground state, where does the energy go? The simplest answer is one photon in the cavity. Now imagine the field already contains a photon. Does the atom emit any faster?

## The dipole approximation

Picture an atom sitting in an electromagnetic field. For an electron of charge $-e$ in a prescribed vector potential $\vec A$, the minimal-coupling Hamiltonian is

$$
\hat{H} = \frac{1}{2m}\left(\hat{p} + e\vec{A}(\vec{r}, t)\right)^2 + V(\vec{r})
$$

But here's a crucial simplification. Optical wavelengths are around $\lambda \sim 500$ nm, while the atom is a few Angstroms across. The spatial variation of the field across the atom is negligible -- $|\vec{k}\cdot\vec{r}| \ll 1$ -- so we can treat the field as spatially uniform at the atom's location.

In the **electric dipole approximation**, we write the interaction in the length gauge as

$$
\hat H_\mathrm{int}=-\hat{\mathbf d}\cdot\hat{\mathbf E}.
$$

The dot product matters. If the transition dipole is perpendicular to the mode's polarization, the coupling vanishes.

## Two levels and one cavity mode

Use $\Ket{e}$ and $\Ket{g}$ for the excited and ground states. The lowering operator $\hat\sigma_-=\Ket{g}\Bra{e}$ takes the atom down one level. Its adjoint $\hat\sigma_+$ takes it up. For a transition with no permanent dipole, the interaction can be written, with a suitable choice of phases, as

$$
\hat H_\mathrm{int}=\hbar g
(\hat a+\hat a^\dag)(\hat\sigma_{+}+\hat\sigma_{-}).
$$

Here $g$ outside a ket is the coupling rate. A product ket lists the photon number first. Apply the emission term to an excited atom and $n$ photons,

$$
\hat a^\dag\hat\sigma_-\Ket{n,e}
=\sqrt{n+1}\Ket{n+1,g}.
$$

The atom loses one excitation and the mode gains one. The matrix element grows by a factor of $\sqrt{2}$ when you start with one photon instead of zero. Even the empty cavity couples to the atom.

## The rotating-wave approximation

Let $\omega_a$ be the atomic transition frequency and $\omega_c$ the cavity frequency. In the interaction picture, the emission term carries a phase $e^{i(\omega_c-\omega_a)t}$. Near resonance that phase changes slowly. Its reverse, $\hat a\hat\sigma_+$, describes absorption.

The other two terms create or remove both excitations together. Their phases turn at $\omega_a+\omega_c$. When $g\sqrt{n+1}\ll\omega_a+\omega_c$ for the occupied states and the detuning is small, many fast cycles fit inside one exchange. Averaging away those terms gives the **rotating-wave approximation**.

Starting in $\Ket{n,e}$, only two amplitudes remain to evolve,

$$
\Ket{\psi(t)}=c_e(t)\Ket{n,e}+c_g(t)\Ket{n+1,g}.
$$

Check the bookkeeping by adding photons to atomic excitations. Both terms give $n+1$. That's why the [Jaynes–Cummings model](./jaynes-cummings) can predict a whole sequence of revivals by solving a collection of two-state problems.

## Key results

* The dipole approximation works because optical wavelengths dwarf atomic sizes ($|\vec{k}\cdot\vec{r}| \ll 1$), reducing the interaction to $-\hat{\vec{d}}\cdot\hat{\vec{E}}$.
* The two-level approximation works when the field couples strongly to one transition and all other transitions are far enough off resonance or weak enough to ignore.
* Coupling a two-level atom to a quantized field produces entangled atom-field states (dressed states) that are neither pure atom nor pure field.

## Questions

1. Under what conditions would the dipole approximation break down? What kind of radiation would you need?
2. Which term would take $\Ket{1,e}$ to $\Ket{0,g}$? What happens to the excitation count, and how rapidly does that term oscillate near resonance?

## Challenge

Write a Python script that constructs the full Rabi Hamiltonian for a two-level atom coupled to a single cavity mode (including counter-rotating terms) and diagonalizes it numerically. Compare the energy spectrum to the Jaynes-Cummings model (without counter-rotating terms) as a function of $g/\omega$. At what coupling strength do the two models diverge significantly? Plot the Bloch-Siegert shift.
