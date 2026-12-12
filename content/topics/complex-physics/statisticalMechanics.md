# Statistical Mechanics

The most probable energy split between two systems maximizes their combined multiplicity. Counting microscopic arrangements connects entropy and temperature.

## Microcanonical Ensemble

The central assumption is the principle of *equal a priori probabilities*: all microstates sharing a given total energy $E$ are equally likely, so $P_i = 1/\Omega$, where $\Omega$ is the total number of microstates at that energy. Boltzmann looked at that formula and realized something profound: entropy is nothing but the logarithm of the number of ways a system can arrange itself:
$$
    S = k_\mathrm{B} \ln \Omega.
$$

The universe drifts toward disorder simply because there are vastly more messy arrangements than tidy ones. From this single formula, temperature emerges as a derived quantity, $1/T = \partial S / \partial E$, measuring how fast the number of accessible states grows when you add energy. If adding a little energy opens up a huge number of new states, the system is cold; if the count barely changes, the system is hot.

## Canonical Ensemble

### Temperature equalizes in equilibrium

Imagine a teacup of water sitting in a room. The teacup is your "system" and the room is your "reservoir." They swap energy, but the total is fixed:
$$
    E_\mathrm{t} = E_\mathrm{s} + E_\mathrm{r}.
$$

The number of microstates factors:
$$
    \Omega(E_\mathrm{s}, E_\mathrm{r})
    = \Omega_\mathrm{s}(E_\mathrm{s}) \, \Omega_\mathrm{r}(E_\mathrm{r}),
$$
so total entropy is the sum $S_\mathrm{t} = S_\mathrm{s} + S_\mathrm{r}$, and the probability of a particular energy split is
$$
    P(E_\mathrm{s}, E_\mathrm{r})
    = \frac{\Omega_\mathrm{s}(E_\mathrm{s}) \, \Omega_\mathrm{r}(E_\mathrm{r})}{\Omega(E_\mathrm{t})}.
$$

Suppose the cup takes a little energy $\delta E$ from the room. The room loses exactly that much. To first order, the total entropy changes by

$$
\delta S_\mathrm{t} =
\left(\frac{1}{T_\mathrm{s}}-\frac{1}{T_\mathrm{r}}\right)\delta E.
$$

If the cup is colder, its gain in entropy outweighs the room's loss. That energy transfer opens up more arrangements. At the most probable split, a tiny transfer in either direction gives no first-order gain, so the temperatures agree.

### Boltzmann distribution

When the system sits in microstate $i$ with energy $E_i$, the reservoir holds $E_\mathrm{t} - E_i$. Taylor-expand the reservoir's entropy (it's enormous, so this works perfectly):
$$
\begin{align*}
    P_i
    &\propto
        \Omega_\mathrm{r}(E_\mathrm{t} - E_i)
    \\&\propto
        \exp \left(
        -\frac{E_i}{k_\mathrm{B}T}
        \right).
\end{align*}
$$

This is the **Boltzmann distribution**: the probability of state $i$ falls off exponentially with its energy. High-energy states are exponentially rare. Temperature controls how steep the falloff is.

### Partition function, free energy, and thermodynamic observables

Think of the partition function as a weighted catalog of every possible arrangement -- each one counted, but high-energy arrangements exponentially discounted. Once you've got this catalog, you can look up any thermodynamic quantity just by taking derivatives. It's the Rosetta Stone of statistical mechanics.

The **partition function** is the normalization constant:
$$
\begin{align*}
    Z &= \sum_i \exp \left(-\frac{E_i}{k_\mathrm{B}T}\right)
        \\&= \sum_i \exp \left(-\beta E_i\right).
\end{align*}
$$
Here $\beta = 1/(k_\mathrm{B}T)$. The probability of state $i$ is $P_i = e^{-\beta E_i}/Z$.

Don't underestimate this humble sum. Once you have $Z$, you can extract *every* thermodynamic quantity by taking derivatives. It's the master key.

The **(Helmholtz) free energy** is
$$
    F = -k_\mathrm{B}T \ln Z = -\frac{1}{\beta}\ln Z = \langle E \rangle - TS.
$$

The **average energy** follows from a $\beta$-derivative:
$$
    \langle E \rangle
    =
    - \frac{\partial}{\partial \beta} \ln Z.
$$

The **heat capacity at fixed volume** (how much energy changes when you nudge the temperature) is
$$
    C
    =
    \frac{\partial \langle E \rangle}{\partial T}
    =
    \frac{1}{k_\mathrm{B} T^2}
    \frac{\partial^2}{\partial \beta^2} \ln Z.
$$

In the canonical ensemble, the heat capacity at fixed volume is proportional to the **variance** of the energy.
$$
    k_\mathrm{B} T^2 C
    =
    \langle E^2 \rangle - \langle E \rangle^2
    =
    (\Delta E)^2.
$$

Why does your coffee behave itself? The energy of $N$ particles scales as $\langle E \rangle \sim N k_\mathrm{B} T$, and the heat capacity as $C \sim N k_\mathrm{B}$. So the fluctuation goes as $\Delta E \sim \sqrt{N}$. The *relative* fluctuation is $\Delta E / \langle E \rangle \sim 1/\sqrt{N}$. For a teaspoon of water ($N \sim 10^{23}$), that's about one part in $10^{11.5}$. That's why your coffee doesn't spontaneously boil in one half and freeze in the other. The law of large numbers isn't just a theorem -- it's the reason thermodynamics works.

From the free energy you can also extract:

**Entropy:**
$$
    S = - \left. \frac{\partial F}{\partial T} \right|_H.
$$

**Magnetization** (for magnetic systems):
$$
    M = - \left.\frac{\partial F}{\partial H} \right|_T.
$$

**Susceptibility** (how sensitive the magnetization is to the applied field):
$$
    \chi_T = - \left.\frac{\partial^2 F}{\partial H^2} \right|_T.
$$

When the energy contains a term $-HM$, differentiating the Boltzmann weights with respect to the field gives a second fluctuation–response relation.

$$
    k_\mathrm{B} T \chi_T
    =
    \langle M^2 \rangle - \langle M \rangle^2.
$$

## A heat capacity peak with just two levels

Give one particle a choice of energies $0$ and $\epsilon$. The upper level has probability $p=e^{-\beta\epsilon}/(1+e^{-\beta\epsilon})$. Since $\langle E\rangle=\epsilon p$ and $\langle E^2\rangle=\epsilon^2 p$, we get

$$
\frac{C_V}{k_\mathrm{B}}=(\beta\epsilon)^2p(1-p).
$$

At low temperature the particle almost always sits in the ground state. At high temperature the two levels are nearly equally populated, so heating barely changes their populations. Between those extremes, the steepest part of the mean energy curve lines up with a peak in heat capacity.

Change **Energy gap** from 1 to 2 below. The simulation uses $k_\mathrm{B}=1$. Doubling both the gap and the temperature leaves $\beta\epsilon$ unchanged. Where should the peak move? Should its height change?

[[simulation two-level-system]]

Computing $Z$ directly is expensive. For an Ising lattice, $Z$ sums over $2^N$ states. [Metropolis sampling](metropolisAlgorithm) uses ratios in which $Z$ cancels.

## Questions

1. Energy fluctuations obey $k_\mathrm{B} T^2 C = \langle E^2 \rangle - \langle E \rangle^2$. What does it mean physically that a system with large energy fluctuations also has a large heat capacity?
2. Two systems at different temperatures are placed in thermal contact. Explain, in terms of counting microstates, why energy flows from the hotter system to the cooler one.

## Challenge

Estimate the relative energy fluctuation $\Delta E / \langle E \rangle$ for a glass of water at room temperature. Roughly how many water molecules are there? What is $1/\sqrt{N}$ numerically? Now imagine a hypothetical detector sensitive enough to measure this fluctuation -- what precision in energy measurement would it need? Compare this to the best calorimeters ever built, and reflect on why thermodynamics is so reliable.
