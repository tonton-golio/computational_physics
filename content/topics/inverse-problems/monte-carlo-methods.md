# Monte Carlo Methods

How likely is a buried fault to extend deeper than 5 km? If you could draw 1,000 plausible fault models from the posterior, you could simply count how many cross that depth. The difficulty is drawing the models in the right proportions.

## Why Sampling?

In the [Bayesian lesson](./bayesian-inversion), we wrote down the posterior distribution $p(\mathbf{m} \mid \mathbf{d})$. That's the full answer to the inverse problem — it tells you which models are plausible and which aren't.

Nonlinear forward models can produce posteriors with multiple modes or curved ridges. Direct integration may then be impractical.

Posterior samples approximate means, variances, correlations and credible intervals.

---

## Monte Carlo Integration: The Basic Idea

The simplest form of Monte Carlo is remarkably straightforward. Want to compute the integral $\int f(\mathbf{x})\,p(\mathbf{x})\,d\mathbf{x}$? Draw $N$ samples from $p$, evaluate $f$ at each one, and average:

$$
\int f(\mathbf{x})\,p(\mathbf{x})\,d\mathbf{x} \approx \frac{1}{N}\sum_{i=1}^N f(\mathbf{x}_i).
$$

For independent draws with $\operatorname{Var}_p(f)<\infty$, the standard error is $\sqrt{\operatorname{Var}_p(f)/N}$. The exponent is independent of dimension, but the variance and cost per draw can grow rapidly.

---

## Geometric Intuition: Throwing Darts

Before full inversion, let's build intuition. Suppose you want to estimate the volume of a sphere inscribed in a cube. Throw random darts at the cube. Count how many land inside the sphere. The ratio estimates the volume fraction.

Try two dimensions first. The disk covers $\pi/4$ of the square. At 1,024 points, expect roughly 804 hits. The hit count has standard deviation $\sqrt{Np(1-p)}\approx13$, with $p=\pi/4$. Change **Seed** a few times to see how much the count varies.

[[simulation sphere-in-cube-mc]]

In the next plot, keep two dimensions and change **Exponent p** from 2 to 1. The accepted region becomes $|x|+|y|\le1$, a diamond with diagonals of length 2. Its area is 2. Can you predict the new fraction before moving the slider?

[[simulation monte-carlo-integration]]

---

## The Problem with Rejection Sampling

For a uniform proposal over a bounded domain containing the target support, **rejection sampling** accepts a candidate with probability

$$
p_{\text{accept}} = \frac{p(\mathbf{x}_{\text{cand}})}{M}, \qquad M \ge \max_{\mathbf{x}} p(\mathbf{x}).
$$

With a proposal density $q$:

$$
p_{\text{accept}} = \frac{p(\mathbf{x}_{\text{cand}})}{M\,q(\mathbf{x}_{\text{cand}})}.
$$

Here $M$ must satisfy $p(x)\le Mq(x)$ everywhere. When both densities are normalized, averaging this probability over proposals gives an acceptance rate of $1/M$. The cube is a poor proposal for the ball in high dimensions. A proposal that closely matches the target can still work well.

---

## Markov Chain Monte Carlo (MCMC)

Instead of generating independent samples from a hard distribution, build a **chain** of samples where each step depends on the previous one. Design the chain so that it spends more time in high-probability regions — exactly where the posterior puts its weight.

With a symmetric proposal, the **Metropolis algorithm** accepts a move from a point of positive target density with probability

$$
p_{\text{accept}} = \min\left(1, \frac{p(\mathbf{m}_{\text{new}})}{p(\mathbf{m}_{\text{current}})}\right)
$$

If a proposal is rejected, record the current model again. Suppose two models have probabilities 0.8 and 0.2 and each always proposes the other. The first moves to the second with probability $1/4$. The reverse move always succeeds. At equilibrium the flow each way is $0.8/4=0.2$.

*If you keep only accepted moves, the two states alternate and your estimate becomes 50–50.* The repeated states account for the time the chain spends in each region.

---

## Practical Diagnostics: Is the Chain Working?

Running MCMC is easy. Knowing whether it *worked* is the hard part.

**Burn-in.** Start several chains far apart. Compare their traces before and after discarding the initial transient. Agreement is useful evidence, but all the chains could miss a distant peak.

**Acceptance rate.** Tiny random-walk proposals can get accepted almost every time while barely moving. Very large moves may be rejected for long stretches. Compare how often chains cross between plausible regions, as in the [posterior walker experiment](./bayesian-inversion).

**Effective sample size.** For the fault question, record 1 when the depth exceeds 5 km and 0 otherwise. Long stretches of similar values make the average less precise than the same number of independent draws. A different quantity, such as slip, can have a different effective sample size on the very same chain.

## Big Ideas

* A count estimates a probability when the samples represent the intended distribution.
* For a Markov chain, rejected proposals matter. Record every state and check how much of the distribution the chain explores.

## What Comes Next

[Geophysical inversion](./geophysical-inversion) puts these diagnostics to work on a buried fault and a glacier.

## Let's Make Sure You Really Got It

1. Why do the corners of a high-dimensional cube make it a poor proposal for a ball?
2. You run 100,000 Metropolis steps and compute the acceptance rate as 78%. Should you be worried, and if so, what should you change? What if the rate is 2%?
3. Two independent Markov chains are started from very different initial points. After 10,000 steps they have converged to the same stationary distribution. What does this tell you — and what does it still not guarantee?
