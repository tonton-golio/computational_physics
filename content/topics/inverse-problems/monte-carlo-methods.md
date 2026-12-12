# Monte Carlo Methods

Markov chain Monte Carlo estimates posterior expectations using correlated samples from transitions that preserve the target distribution.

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

[[simulation sphere-in-cube-mc]]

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

This works fine in low dimensions. But in high dimensions, the acceptance rate plummets. Think about it: in 100 dimensions, almost all the volume of the cube is in the corners, far from the target distribution. You'd throw billions of darts and accept almost none.

We need a smarter strategy.

---

## Markov Chain Monte Carlo (MCMC)

Instead of generating independent samples from a hard distribution, build a **chain** of samples where each step depends on the previous one. Design the chain so that it spends more time in high-probability regions — exactly where the posterior puts its weight.

With a symmetric proposal, the **Metropolis algorithm** accepts a move from a point of positive target density with probability

$$
p_{\text{accept}} = \min\left(1, \frac{p(\mathbf{m}_{\text{new}})}{p(\mathbf{m}_{\text{current}})}\right)
$$

That tiny chance of going downhill is what lets the walker escape local valleys and explore the entire mountain range. After enough steps, the chain "forgets" where it started and its samples are drawn from the true posterior. The histogram of visited models *is* the posterior distribution.

---

## Practical Diagnostics: Is the Chain Working?

Running MCMC is easy. Knowing whether it *worked* is the hard part.

**Burn-in.** The chain starts wherever you initialized it, which might be far from the posterior. The initial samples are garbage — discard them. How many? Plot the chain's trajectory and look for where it "settles down."

**Acceptance rate.** If you accept everything (rate ~100%), your steps are too tiny and you're barely moving. If you accept almost nothing (rate ~1%), your steps are too big and you keep proposing implausible models. For Gaussian targets, optimal acceptance is around 23% in high dimensions, 44% in one dimension.

---

Autocorrelation reduces the effective sample size for many observables. Compare chains from dispersed starting points and check whether each visits the relevant modes.

## Questions
1. Why does rejection sampling fail in high dimensions, even when the proposal distribution is reasonable? Describe what happens geometrically as dimension increases.
2. You run 100,000 Metropolis steps and compute the acceptance rate as 78%. Should you be worried, and if so, what should you change? What if the rate is 2%?
3. Two independent Markov chains are started from very different initial points. After 10,000 steps they have converged to the same stationary distribution. What does this tell you — and what does it still not guarantee?
