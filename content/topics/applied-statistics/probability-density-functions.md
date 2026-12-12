# Probability Density Functions

A **probability density function** describes how probability is distributed across a continuous range of outcomes.

## What is a PDF?

A PDF is a density, not a probability -- the same way mass density isn't mass. You need to integrate over a region to get an actual probability:

$$
P(a \leq X \leq b) = \int_{a}^{b} f(x) \, dx
$$

The **cumulative distribution function** (CDF) accumulates probability from $-\infty$:

$$
F_X(x) = \int_{-\infty}^{x} f(x') \, dx'.
$$

It answers a simple question: what fraction of outcomes fall below $x$?

## Common Distributions

Different physical processes give rise to different distributions. Learn the situation, and the distribution follows.

### Binomial

Flip a coin $N$ times, each with probability $p$ of heads. How many heads? Imagine you're actually doing this -- you flip ten times and get seven heads. Is $p = 0.5$? Probably not. Is $p = 0.7$? More like it. We'll formalize that intuition soon.

The binomial distribution counts the outcomes:

$$
\begin{aligned}
f(n;N,p) &= \frac{N!}{n!(N-n)!}p^n(1-p)^{N-n}\\
\mathbb E[n] &= Np \\
\sigma^2 &= Np(1-p)
\end{aligned}
$$

Any time you have a fixed number of independent yes/no trials with the same probability, the binomial is your distribution.

### Poisson

Now imagine a huge number of trials ($N\rightarrow \infty$), each with a tiny success probability ($p\rightarrow 0$), but the expected count stays finite ($Np\rightarrow\lambda$). The binomial simplifies to:

$$
f(n, \lambda) = \frac{\lambda^n}{n!}e^{-\lambda}
$$

**Example**: Millions of people drive every day ($N\rightarrow\infty$), each with a tiny crash probability ($p\rightarrow 0$), but some number of crashes happen every year ($\lambda\neq 0$).

[[simulation poisson-to-gaussian]]

The Poisson mean and variance are both $\lambda$. If you observe $N$ events, $\sqrt{N}$ estimates the standard deviation of repeated counts. For 100 events that gives about 10. For an empty bin the estimate breaks down. Observing zero events still leaves room for a small positive rate.

The sum of independent Poissons is itself Poisson: $\lambda = \lambda_a + \lambda_b$. And when $\lambda$ gets large ($\gtrsim 20$), it approaches a Gaussian. Nature keeps converging on that bell curve.

### Gaussian

The star of the show:

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\left[-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2\right]
$$

Sums of many independent contributions with finite variances can be approximately Gaussian when no single contribution dominates.

[[simulation applied-stats-sim-2]]

### What changes when you collect more data?

Set **Binomial n** to 100 and **Binomial p** to 0.2. Each sample counts successes in 100 trials. Predict where the histogram should peak and how far a typical count strays from the center. You should get a mean of 20 and a standard deviation of $\sqrt{100(0.2)(0.8)}=4$.

[[simulation applied-stats-sim-7]]

Raise **Samples** from 50 to 5,000. The relative heights of the bars settle down, yet the spread of individual counts stays near 4. The *mean* of the counts gets more precise. Its standard error falls by a factor of ten. Can you spot the slightly wider distribution with the same mean in the Poisson panel?

### Student's t-Distribution

For a normal sample with unknown variance, the standardized sample mean using the sample standard error follows Student’s $t$-distribution. Its heavier tails account for uncertainty in the variance estimate. They approach Gaussian tails as the sample grows.

## Maximum Likelihood Estimation

### Estimating a coin bias

Suppose 10 independent flips yield 7 heads. Compare $p = 0.5$, $p = 0.7$ and $p = 0.99$. The middle value maximizes the probability of this count over all possible $p$.

Another 6 heads in 10 flips gives 13 in 20 overall, so $\hat{p} = 0.65$. Under independent sampling the standard error falls with the inverse square root of the number of flips.

> **Challenge.** Which $p$ maximizes the likelihood of 6 heads in 10 flips? Verify that $\hat{p} = 0.6$.

[[simulation likelihood-surface]]

Mathematically, the **likelihood** is the probability of the data as a function of the parameters:

$$
\mathcal{L}(\theta) = \prod_i f(x_i; \theta)
$$

In practice you maximize the **log-likelihood** (products of small numbers cause numerical grief):

$$
\ln\mathcal{L}(\theta) = \sum_i \ln f(x_i; \theta)
$$

For Gaussian data, minimizing $-2\ln\mathcal{L}$ is equivalent to minimizing $\chi^2$ -- a connection we'll exploit heavily in [chi-square fitting](./chi-square-method).

The likelihood is the bridge between frequentist and Bayesian statistics. In the [Bayesian framework](./bayesian-statistics), you multiply it by a *prior* to get a *posterior*. Same engine, different questions.

### Why MLE Works Well

Three desirable properties. **Consistent**: more data means the estimate homes in on the truth, like an archer improving with practice. **Asymptotically normal**: for large samples, the estimator becomes Gaussian, making confidence intervals straightforward. **Efficient**: among all consistent estimators, MLE achieves the smallest possible variance -- the Cramer-Rao bound. No method can do better in the large-sample limit.

### The Fitting Procedure

1. **Choose a model**: which PDF describes the data?
2. **Write the likelihood** for your observations.
3. **Optimize**: find the $\theta$ that maximizes $\mathcal{L}$ (typically numerically).
4. **Assess**: does the model actually describe what you see?

Now you have distributions and a method for fitting them. But why do Gaussian errors keep appearing everywhere? That's the mystery the central limit theorem solves next.

> **Challenge.** How does the likelihood for $p$ change if the same fraction of heads occurs in 100 flips?

## Key results

* Integrate a probability density over an interval to obtain its probability.
* A Poisson variable has equal mean and variance. The square root of the observed count estimates the standard deviation.
* Maximum likelihood selects the parameter values that maximize the likelihood of the observations.
* Under regularity conditions, maximum likelihood estimators are asymptotically efficient.

## Questions

1. You count 25 photons in one second. What's your best estimate of the true rate, and what's the uncertainty? (Hint: Poisson.)
2. A friend fits a Gaussian to 8 data points and calls it definitive. What distribution should they use instead, and why do the tails matter?
3. You flip a coin 20 times, get 14 heads. Roughly what $p$ maximizes the likelihood? How would 14 out of 200 change things?

## Challenge

You collect 50 measurements and see two peaks in the histogram -- neither Gaussian nor Poisson. Describe a strategy for fitting with MLE. What model would you try first? How would you choose between a single component and a two-component mixture? What would the residuals tell you?
