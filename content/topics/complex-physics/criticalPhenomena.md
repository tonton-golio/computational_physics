# Critical Phenomena

Near a continuous transition, correlations extend far beyond the lattice spacing. A magnet and a fluid can share critical exponents despite different microscopic interactions.

## Universality

Systems in the same **universality class** share identical critical exponents. For short-range systems, two important inputs are:

1. The **spatial dimensionality** $d$.
2. The **symmetry of the order parameter** (scalar, vector, tensor, etc.).

The liquid-gas critical point and the 3D Ising ferromagnet belong to the same class because both have a scalar order parameter in 3 dimensions -- even though one involves molecules bouncing around and the other involves quantum spins on a lattice. Nature doesn't care about the details. She cares about symmetry and dimension.

## Critical Exponents and Scaling Laws

Near $T_c$, thermodynamic quantities diverge or vanish as power laws. The **reduced temperature** $t = (T - T_c)/T_c$ measures distance from criticality.

* **Order parameter**: $m \sim |t|^\beta$ for $T < T_c$.
* **Susceptibility**: $\chi \sim |t|^{-\gamma}$.
* **Heat capacity**: $C \sim |t|^{-\alpha}$.
* **Correlation length**: $\xi \sim |t|^{-\nu}$.
* **Correlation function at $T_c$**: $G(r) \sim r^{-(d-2+\eta)}$.

These exponents aren't independent. **Scaling relations** connect them:

$$
\alpha + 2\beta + \gamma = 2 \qquad \text{(Rushbrooke)},
$$

$$
\gamma = \nu(2 - \eta) \qquad \text{(Fisher)},
$$

$$
\nu d = 2 - \alpha \qquad \text{(Josephson / hyperscaling)}.
$$

These relations let you predict exponents from one another where the scaling assumptions hold. Hyperscaling needs special care. For instance, inserting the mean-field values $\nu=1/2$ and $\alpha=0$ into $\nu d=2-\alpha$ gives $d=4$. Above four dimensions the short-range Ising model has mean-field exponents and violates this hyperscaling relation.

## Mean-Field Theory and Its Limitations

Mean-field gives exponents: $\beta = 1/2$, $\gamma = 1$, $\alpha = 0$, $\nu = 1/2$. These are exact above $d_c = 4$. Below it, fluctuations bite:

| Exponent | Mean-field | 2D Ising | 3D Ising |
|----------|-----------|----------|----------|
| $\beta$  | 1/2       | 1/8      | 0.326    |
| $\gamma$ | 1         | 7/4      | 1.237    |
| $\nu$    | 1/2       | 1        | 0.630    |

In 2D, $\beta$ drops from $1/2$ to $1/8$ -- magnetization vanishes *much* more slowly than mean-field predicts. The susceptibility diverges almost twice as fast. Fluctuations matter enormously.

### Can a short chain fool you?

The [one-dimensional chain](./transferMatrix) has no transition at positive temperature. Yet its correlation length can exceed the chain length. A snapshot of aligned spins then looks remarkably like an ordered phase.

Set **Size** to 20 and **Steps** to 12,000. Increase **Beta** from 0.2 to 1.8 to cool the chain, then try **Re-run**. Watch how long the magnitude of the magnetization stays near one. At low temperatures a short run can also get stuck with several domains.

[[simulation phase-transition-ising-1d]]

Read the horizontal axes carefully. The Monte Carlo trace follows one finite chain at zero field through time. The transfer matrix curve sweeps inverse temperature for an infinite chain in a small field $h=0.1$. The field favors one direction. To test spontaneous order, you'd need the magnetization as the field tends to zero after taking the infinite-chain limit.

## The Renormalization Group

Zoom out, average the small wiggles, and the big picture looks almost the same -- except a few numbers (the relevant ones) change. Keep zooming and those numbers flow to fixed points. That flow is universality itself.

More precisely, the RG procedure goes:

1. **Block spins**: group neighbors into blocks, define a new effective spin for each.
2. **Rescale**: shrink the lattice back to its original size.
3. **Renormalize**: adjust coupling constants so the partition function is preserved.

This defines a flow in coupling-constant space. **Fixed points** correspond to scale-invariant systems -- the critical points. **Relevant** directions drive you away from criticality (temperature, field). **Irrelevant** directions shrink to zero (lattice structure, interaction range). Two systems with different microscopic details but the same relevant variables flow to the same fixed point. Same fixed point, same exponents. That's universality.

## Correlation Functions

The **two-point correlation function** measures how fluctuations at two points are statistically related:

$$
G(\mathbf{r}) = \langle s(\mathbf{0}) \, s(\mathbf{r}) \rangle - \langle s \rangle^2.
$$

Away from $T_c$, correlations decay exponentially: $G(r) \sim e^{-r/\xi}$. At $T_c$, $\xi \to \infty$ and correlations decay as a power law: $G(r) \sim r^{-(d-2+\eta)}$.

The divergence of $\xi$ means fluctuations at one point influence points arbitrarily far away. The system has no characteristic length scale, so it can't "know" about microscopic details. That's the physical origin of universality.

## Finite-Size Scaling

In simulations, $L$ is finite, so true divergences can't occur. **Finite-size scaling** connects finite-system data to infinite-system behavior:

$$
\chi(t, L) = L^{\gamma/\nu} \, \tilde{\chi}(t \, L^{1/\nu}),
$$

where $\tilde{\chi}$ is a universal scaling function. Plot $\chi / L^{\gamma/\nu}$ versus $t L^{1/\nu}$ for different system sizes. When the exponents are correct, all curves collapse onto a single master curve. This **data collapse** gives us two separate predictions. Doubling $L$ in the 2D Ising model makes the peak about $2^{7/4}\approx3.36$ times taller and half as wide.

The curves below are synthetic, generated with those powers. Hold $1/\nu=1$ and lower $\gamma/\nu$ from 1.75 to 1. Which size now stands tallest in the rescaled plot? Restore 1.75 and change only $1/\nu$ to see the widths separate.

[[simulation data-collapse]]

In [percolation](percolation), the occupation probability $p$ controls connectivity. Near $p_c$, clusters occur on many scales.

## Questions

1. The 3D Ising magnet and the liquid-gas critical point are in the same universality class. What is the shared symmetry?
2. The correlation function switches from exponential decay to power-law decay at $T_c$. What does this reveal about the structure of the system at criticality?
3. What happens to the data collapse when you use mean-field exponents instead of the correct ones?

## Challenge

Imagine you only have the four unscaled curves. Estimate $\gamma/\nu$ from the ratio of peak heights for two sizes and $1/\nu$ from the ratio of widths at half maximum. Repeat with the two largest sizes. How would a coarse temperature grid bias the estimates for the narrowest peak?
