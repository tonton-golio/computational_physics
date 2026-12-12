# Cavity QED

## Coupling and loss rates

A cavity can return an emitted photon to the atom. The coupling strength competes with photon leakage and atomic decay.

Compare three rates.
* $g$: atom-cavity coupling strength (how fast they talk)
* $\kappa$: cavity decay rate (how fast photons leak out)
* $\gamma$: atomic decay rate (how fast the atom emits into non-cavity modes)

**Strong coupling** ($g \gg \kappa, \gamma$) allows repeated exchange of excitations before decay. Signatures include coherent Rabi oscillations and vacuum Rabi splitting.

In the **bad-cavity limit** $\kappa\gg g,\gamma$, a photon usually escapes before the atom reabsorbs it. On resonance this opens an additional decay channel.

## The Purcell effect

Place an atom in a resonant cavity and its spontaneous emission rate changes. The **Purcell factor** gives the enhancement:

$$
F_P = \frac{3}{4\pi^2}\left(\frac{\lambda}{n}\right)^3\frac{Q}{V}
$$

For a resonant emitter at a field antinode with its dipole aligned to the mode, the added decay rate in this limit is $\Gamma_\text{cav}\approx4g^2/\kappa$.

Increasing $Q=\omega_c/\kappa$ keeps a photon in the cavity longer. Decreasing the mode volume $V$ concentrates its electric field and increases $g$. Those two changes improve the chance of reabsorption in different ways. Once repeated exchanges become visible, the simple bad-cavity decay formula no longer applies.

## Experimental platforms

**Microwave cavity QED** (Haroche and colleagues): Rydberg atoms fly through superconducting microwave cavities with photon lifetimes up to 0.1 seconds. Strong coupling with $g/2\pi \sim 50$ kHz.

**Optical cavity QED** (Kimble and colleagues): alkali atoms trapped in high-finesse Fabry-Perot cavities. Strong coupling at optical frequencies with $g/2\pi \sim 10$-$100$ MHz.

**Circuit QED**: superconducting qubits coupled to microwave transmission-line resonators. Here the "atom" is an engineered circuit with a dipole moment thousands of times larger than a natural atom, giving $g/2\pi \sim 100$ MHz. Strong coupling is easy. This is the dominant platform for quantum computing today (IBM, Google, and others).

## One photon going back and forth

The simulation isolates the exchange by setting both loss rates to zero. Starting with an excited atom and an empty cavity, the ground-state probability is

$$
P_g(t)=\frac{4g^2}{\Omega^2}\sin^2\left(\frac{\Omega t}{2}\right),
\qquad \Omega^2=\Delta^2+4g^2.
$$

Keep the coupling at $g=0.05$ rad/s and increase the detuning $\Delta$ from 0 to 0.10 rad/s. The oscillations speed up but only half the population can now reach the ground state. Check the **Period** readout as well as the peak height. The plot always fits ten periods into the available width.

[[simulation vacuum-rabi-oscillation]]

## Cat states in a cavity

A **Schrödinger cat state** combines two coherent states with opposite amplitudes. The two choices of relative sign give

$$
\Ket{\text{cat}_\pm} = \mathcal{N}_\pm(\Ket{\alpha} \pm \Ket{-\alpha})
$$

In the [number basis](./coherent-states), replacing $\alpha$ with $-\alpha$ multiplies the amplitude of $\Ket{n}$ by $(-1)^n$. Adding the two states cancels every odd term. Subtracting them cancels every even term.

In cavity QED, cat states are generated using the dispersive interaction. Start with an atom in a superposition $(|e\rangle + |g\rangle)/\sqrt{2}$ interacting dispersively with $\Ket{\alpha}$. At time $\chi t = \pi/2$, the atom and field become entangled. A subsequent $\pi/2$ pulse and measurement on the atom projects the cavity into a cat state.

At zero bath temperature the initial loss of coherence between $\Ket{\alpha}$ and $\Ket{-\alpha}$ has rate $2\kappa|\alpha|^2$. Greater separation makes the states easier for the environment to distinguish.

Leave the imaginary part of $\alpha$ at zero and switch $\Phi$ from 0° to 180°. The central Wigner fringe flips sign as the state changes from even to odd. Now lower the real part of $\alpha$ toward zero. The odd state loses its vacuum term, so the first surviving amplitude is proportional to $\alpha\Ket{1}$. After normalization, the limiting picture is the one-photon state.

[[simulation wigner-cat-state]]

## Decoherence and quantum jumps

The system dynamics with dissipation follow the **master equation**:

$$
\frac{d\hat{\rho}}{dt} = -\frac{i}{\hbar}[\hat{H}, \hat{\rho}] + \kappa\mathcal{D}[\hat{a}]\hat{\rho} + \gamma\mathcal{D}[\hat{\sigma}_-]\hat{\rho}
$$

where $\mathcal{D}[\hat{O}]\hat{\rho} = \hat{O}\hat{\rho}\hat{O}^\dag - \frac{1}{2}\{\hat{O}^\dag\hat{O}, \hat{\rho}\}$.

In a photon-counting description, the conditional state evolves under a non-Hermitian effective Hamiltonian between detections. Detecting a photon leaking from the cavity applies $\hat a$ to the state, followed by normalization.

## Key results

* Coherent exchange is easiest to resolve when $g\gg\kappa,\gamma$.
* Spontaneous emission is not a fixed atomic property -- it's an atom-environment interaction. Change the cavity, change the decay rate (Purcell effect).
* Cat states can be created and observed, and their decoherence scales as $|\alpha|^2$ -- bigger cats die faster.
* Circuit QED extends this physics to superconducting chips, making strong coupling routine and powering modern quantum computing.

## Questions

1. Two cavities have the same $Q/V$ but different values of $Q$. Must they show the same number of visible oscillations before the photon escapes?
2. Cat state decoherence scales as $2\kappa|\alpha|^2$. Why do bigger superpositions die faster? Relate this to the distinguishability of $\Ket{\alpha}$ and $\Ket{-\alpha}$.

## Challenge

Write a Python script (using QuTiP or similar) that solves the master equation for the Jaynes-Cummings model with cavity decay. Start on resonance from $\Ket{0}\otimes\Ket{e}$ with $\gamma=0$ and track $\langle\hat{n}(t)\rangle$ and $\langle\hat{\sigma}_z(t)\rangle$ as you sweep from the bad-cavity limit ($\kappa \gg g$) to the strong-coupling limit ($g \gg \kappa$). Show that in the bad-cavity limit, the atom decays at the Purcell rate $4g^2/\kappa$, while in strong coupling you see damped Rabi oscillations.
