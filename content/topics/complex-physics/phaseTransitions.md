# Phase Transitions

At the Curie temperature a ferromagnet loses spontaneous magnetization. Local moments persist as long-range order disappears.

## Key results

* An order parameter is a number that's zero above the transition and nonzero below -- the system's way of "announcing" that it's chosen a preferred state.
* Phase transitions are fundamentally about symmetry breaking: the Hamiltonian treats "all up" and "all down" equally, yet the system spontaneously chooses one.
* Mean-field theory tames the many-body problem by replacing all the messy neighbor-neighbor interactions with a single average field -- the "wisdom of the crowd" acting on each individual.
* Dropping the fluctuation-fluctuation term $\delta s_i \, \delta s_j$ is the mean-field approximation: it works well when each spin has many neighbors, and fails badly in low dimensions where fluctuations dominate.

## Ising Model Simulation

Set **Size** to 20 and **Steps** to 40,000. Each step attempts one flip, so each of the 400 sites gets about 100 attempts on average. That's 100 **sweeps**. Double the side length at fixed step count and each site gets only a quarter as many attempts.

The slider controls inverse temperature $\beta=1/T$ in units with $J=k_\mathrm{B}=1$. Compare 0.20, 0.44 and 0.70. Each change starts a fresh random lattice. Use **Snapshot** to follow a single run, then **Re-run** to see how much the result varies.

[[simulation ising-model]]

Look for patches of aligned spins near $\beta_c\approx0.44$. At larger $\beta$, two large patches pointing opposite ways can survive a long time. Inside each patch most bonds already have their lowest energy. If the patches are similar in size, their magnetizations nearly cancel. A low energy and a small total $|M|$ can tell a consistent story.

The plot shows the magnitude of the total spin. Divide by the site count to compare $|m|$ across sizes. Taking the absolute value keeps the two equally likely directions from cancelling when you average over runs.

## Mean-Field Hamiltonian

Can we build a simple theory of this transition? The exact Hamiltonian couples every spin to its neighbors:
$$
    \mathcal{H}
    =
    -J \sum_{\langle i j \rangle} s_i s_j - h \sum_i s_i.
$$

The trouble is the $s_i s_j$ coupling -- it ties every spin to its neighbors, and those neighbors to *their* neighbors, creating a tangled web.

Instead of worrying about every neighbor, we say "each spin feels the average field created by all the others." That one trick turns the nightmare of $10^{23}$ interactions into a single self-consistent equation. Watch what happens.

Decompose each spin into its mean and a fluctuation: $s_i = m + \delta s_i$. The product of two neighbors becomes:
$$
\begin{align*}
    s_i s_j
    &=
    (m + \delta s_i)(m + \delta s_j)
    \\& \approx
    -m^2 + m(s_i + s_j).
\end{align*}
$$

We dropped the $\delta s_i \, \delta s_j$ term -- that's the mean-field approximation. We're saying correlated fluctuations between two spins are small enough to ignore. (Good when each spin has many neighbors. Terrible in low dimensions.)

Each of $N$ spins has $z$ neighbors, so there are $Nz/2$ distinct bonds. Substitution gives

$$
\begin{align*}
    \mathcal{H}_\mathrm{MF}
    &=
    \frac{J N z}{2} m^2
    - (Jzm + h) \sum_i s_i.
\end{align*}
$$

Look at what happened: the spins have decoupled! Each spin now sees an effective field $(Jzm + h)$ that depends on the *average* magnetization, not on the actual values of its neighbors. This makes the problem exactly solvable.

The [mean-field solution](meanFieldResults) predicts how magnetization vanishes near $T_c$.

## Questions

1. The order parameter of a magnet is the magnetization $m$. Can you think of an order parameter for the liquid-gas phase transition? Why does it go to zero at the critical point?
2. In a 1D chain where each spin has only two neighbors, why would you expect the mean-field approximation to be especially poor?
3. When a ferromagnet cools below $T_c$, it spontaneously picks one direction -- even though both have the same energy. What "breaks" this symmetry in a real experiment?

## Challenge

Consider a mean-field model where $N$ people each hold an opinion $s_i = \pm 1$, influenced by the average opinion of the group. Write down the self-consistency equation for the average opinion $m = \langle s_i \rangle$ as a function of "social coupling" $J$ and "temperature" $T$ (noise/uncertainty). Find the critical coupling $J_c$ at which consensus can first emerge. What happens as $N \to \infty$?
