# Continuum Approximation

The **continuum approximation** averages particles into density and velocity fields. Each averaging volume must contain many particles yet resolve spatial variations.

## Density fluctuations

For $N$ molecules of mass $m$ in volume $V$, the local density is

$$
\rho = \frac{N m}{V}
$$

For independent particles in a small cell of an ideal gas, the count is approximately Poisson. The standard deviation of the count grows as the square root of its mean, giving
$$
\frac{\Delta \rho}{\rho} = \frac{\Delta N}{N} = \frac{1}{\sqrt{N}}
$$

Look at the same 600 particles through three grids. A fine grid has $20^2$ cells, so each contains just 1.5 particles on average. The coarsest grid has nine cells with about 67 particles each. Where would one extra particle change your density estimate the most?

[[simulation density-fluctuations]]

You pay for the smoother map by losing detail. A density gradient inside a cell disappears into the average. For a relative precision of $\epsilon = 10^{-3}$, the Poisson estimate calls for $N \geq \epsilon^{-2} = 10^6$ molecules in your box. The smallest cube that meets this condition has side length
$$
L_{\text{micro}} = \epsilon^{-2/3} L_{\text{mol}}
$$
where $L_{\text{mol}}$ is the typical spacing between molecules:
$$
L_{\text{mol}} = \left( \frac{V}{N} \right)^{1/3} = \left( \frac{M_{\text{mol}}}{\rho N_A} \right)^{1/3}
$$

For air at sea level, $L_{\text{mol}} \approx 3 \times 10^{-9}$ m. So $L_{\text{micro}} \approx 3 \times 10^{-7}$ m -- about 300 nanometers. The particle-count contribution to the relative uncertainty is then about 0.1%. Compare this prediction with the simulated counts.

[[simulation averaging-volume]]

## Macroscopic Smoothness

Having enough molecules in each box is necessary but not sufficient. You also need the density to change *gradually* from one box to the next. If density jumps wildly between neighboring cells, "smooth" is a lie and your derivatives are meaningless.

We require:
$$
\left| \frac{\partial \rho}{\partial x} \right| < \frac{\epsilon \, \rho}{L_{\text{micro}}}
$$

This defines a macroscopic length scale:
$$
L_{\text{macro}} = \epsilon^{-1} L_{\text{micro}}
$$

If your physical situation varies on length scales larger than $L_{\text{macro}}$, the continuum approximation is valid. For air with $\epsilon = 10^{-3}$, that's about $L_{\text{macro}} \approx 0.3$ mm. Still tiny.

But here's the catch: at *interfaces* between different materials -- the surface of a water droplet, the edge of a steel beam -- properties change over distances comparable to $L_{\text{mol}}$. Way too sharp. So we handle these as **surface discontinuities** with boundary conditions, not as continuous fields.

## Velocity Fluctuations and the Knudsen Number

For fluids there's another wrinkle. Molecules buzz around with thermal energy. The root-mean-square molecular speed is:
$$
v_{\text{mol}} = \sqrt{\frac{3 R T}{M_{\text{mol}}}}
$$

For air at room temperature, that's about 500 m/s. If you're measuring a gentle breeze, the thermal jitter dwarfs your signal. Slow-moving flows need *bigger* averaging volumes than fast ones.

And here's the most vivid way to think about all of this. The average distance a molecule travels between collisions is the **mean free path** $\ell$. For air at sea level, $\ell \approx 68$ nm. The continuum approximation holds when your measuring stick is much longer than $\ell$:
$$
\text{Kn} = \frac{\ell}{L} \ll 1
$$

This is the **Knudsen number**. When Kn $\ll 1$, molecules collide so frequently within your length scale that they've thoroughly mixed their information, and the continuum picture is reliable. When Kn $\sim 1$ or larger -- gas flow through nanoscale pores, spacecraft re-entering the upper atmosphere -- the continuum approximation breaks down and you need kinetic theory.

## Questions

1. The mean free path in air at sea level is about 68 nm. A microchip has features down to ~7 nm. Does the continuum approximation hold inside those features? What number would you compute to decide?
2. Why do slow-moving flows require a *larger* spatial averaging volume than fast-moving flows to achieve the same relative precision in the velocity field?

## Challenge

Estimate the minimum length scale at which the continuum approximation holds for (a) air at sea level and (b) the upper atmosphere at 100 km altitude, where the mean free path is roughly 100 mm. At what altitude does the Knudsen number for a 1-meter spacecraft first exceed 0.1? What changes about the physics of drag at that altitude?
