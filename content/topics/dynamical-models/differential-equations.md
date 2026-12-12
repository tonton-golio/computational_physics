# Differential Equations in a Nutshell

A tap runs into a bathtub with the drain open. As the water rises, it drains faster. The water level eventually stops changing even though the tap is still running. How can we predict both the final level and how long it takes to get close?

The same balance describes a simple counting model. Let $n(t)$ be the mean number of molecules at time $t$. Individual counts are integers, but an average over many copies of the system can vary smoothly.

## Creation: molecules appearing at a constant rate

Suppose mRNA is created at a constant rate $k$ (molecules per unit time). With no losses, the mean count after a short time $\Delta t$ goes from $n(t)$ to

$$
n(t+\Delta t) = n(t) + k \, \Delta t.
$$

> *New count = old count + however many were made during the interval.*

Rearranging and taking the limit $\Delta t \rightarrow 0$:

$$
\frac{\mathrm{d} n(t)}{\mathrm{d} t} = k.
$$

The solution is $n(t) = n(0) + kt$ -- a straight line. Molecules pile up forever. Clearly something's missing.

## Degradation: molecules falling apart

Suppose each molecule has the same chance per unit time $\Gamma$ of disappearing. In a short interval $\Delta t$, the mean number lost is approximately $\Gamma n(t)\Delta t$. With the tap off, the rate equation becomes

$$
\frac{\mathrm{d} n(t)}{\mathrm{d} t} = -\Gamma \, n(t).
$$

> *The more molecules you have, the faster they vanish.*

The solution is $n(t) = n(0) \, e^{-\Gamma t}$ -- exponential decay. You can also think of this as the **half-life** $t_{1/2} = \ln 2 / \Gamma$, the time for half the molecules to be gone, or the **time constant** $\tau = 1/\Gamma$, the time to drop to about 37%.

## The full picture: creation and degradation together

Combine both. This is the bathtub equation:

$$
\frac{\mathrm{d} n(t)}{\mathrm{d} t} = k - \Gamma \, n(t).
$$

> *Rate of change = what's being made minus what's falling apart.*

At **steady state** the mean stays fixed because the two rates balance. Set the left side to zero.

$$
0 = k - \Gamma \, n_\mathrm{ss} \quad \Longrightarrow \quad n_\mathrm{ss} = \frac{k}{\Gamma}.
$$

Measure the gap from this level, $u(t)=n(t)-n_\mathrm{ss}$. Substitute $n=u+n_\mathrm{ss}$ in the equation. The constant terms cancel because $k=\Gamma n_\mathrm{ss}$, leaving $\dot u=-\Gamma u$. We already know how to solve that one.

$$
n(t)=n_\mathrm{ss}+[n(0)-n_\mathrm{ss}]e^{-\Gamma t}.
$$

*The gap shrinks by the same fraction in the same time whether you start above or below the final level.*

Set $k=10$ and $\Gamma=0.2$. All three curves start at zero with slope 10. The default curve approaches 50. Its faster neighbor doubles the loss rate and approaches 25, while the slower one approaches 100. Turn on the analytical labels to check.

[[simulation bathtub-dynamics]]

Double both sliders to $k=20$ and $\Gamma=0.4$. The default level is still 50, yet the time constant falls from 5 to 2.5. Check the time axis carefully. The plot always spans five default time constants.

## When the loss rate has dynamics of its own

Imagine that the loss rate of a prey population $x$ depends on how many predators $y$ are hunting. Each encounter can feed a predator, so the two populations change together. In the Lotka–Volterra model,

$$
\dot x=x(\alpha-\beta y),\qquad \dot y=y(\delta x-\gamma).
$$

For both populations to stay positive and constant, both parentheses must vanish. With the default rates, set **Initial Prey** to $\gamma/\delta=20$ and **Initial Predator** to $\alpha/\beta=10$. Both curves should stay flat.

[[simulation lotka-volterra]]

Drop the predator count to 5. Prey grow first. Once prey exceed 20 the predators start to grow too. Find the first prey peak and check whether the predator count is crossing 10. The path in the phase plane closes around the equilibrium. Why does it return to the same loop?

The quantity $H=\delta x-\gamma\log x+\beta y-\alpha\log y$ stays constant for positive populations. Substitute the two rates into its time derivative and the two terms cancel.

$$
\dot H=(\delta x-\gamma)(\alpha-\beta y)+(\beta y-\alpha)(\delta x-\gamma)=0.
$$

The first two plots use fourth-order Runge–Kutta steps on the logarithms of the populations. The bands in the last plot come directly from $H$. At each prey turning point, set $y=\alpha/\beta$ and solve for the two possible values of $x$ on the initial orbit. Try setting the initial populations back to 20 and 10. Why do the bands pinch together at $\alpha=1$?

## Big Ideas

* The ratio $k/\Gamma$ fixes the steady level. Measuring that level alone cannot tell you both rates.
* The time to close half the gap is $\ln(2)/\Gamma$. This gives you a second measurement that separates the two rates.

## What Comes Next

What happens when the output of one such system feeds a second? [Transcription and translation](./transcription-translation) introduces two time constants and a delay between the responses.

## Check Your Understanding

1. Why do the three curves have the same initial slope even though their final levels differ?
2. Start at 80 with a steady level of 50. Where will the mean be after one half-life?
3. A curve levels off at 30 and takes 2 minutes to close half the gap. What are the units and values of $k$ and $\Gamma$?

## Challenge

Approximate the solution with the update $n_{j+1}=n_j+\Delta t(k-\Gamma n_j)$. Subtract the steady level from both sides. For which step sizes does the gap shrink smoothly, change sign, or grow? Compare with the exact curve. Which oscillations come from your numerical method?
