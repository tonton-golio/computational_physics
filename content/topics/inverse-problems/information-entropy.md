# How Much Did the Data Really Teach You?

Entropy quantifies uncertainty in a distribution. Relative entropy can measure how far a measurement moves the posterior from the prior.

## Shannon Entropy: Measuring Uncertainty

If $X$ is a random variable taking values with probabilities $p_i$, the **Shannon entropy** is:

$$
H(X) = -\sum_i p_i \log p_i.
$$

What does this mean? Think of it as the average surprise. If one outcome is nearly certain ($p_1 \approx 1$), there's almost no surprise when it happens — entropy is low. If all outcomes are equally likely, every observation is maximally surprising — entropy is high.

A fair die has entropy $\ln 6\approx1.79$ nats. If one face has probability 0.9 and each of the others has probability 0.02, the entropy is about 0.486 nats.

[[simulation entropy-demo]]

For a fixed finite set of outcomes, the uniform distribution maximizes entropy. A point mass has entropy zero.

---

## KL Divergence: The Extra Surprise

Now suppose you have two distributions: $P$ (the truth) and $Q$ (your model). The **Kullback-Leibler divergence** measures how much *extra* surprise you experience by using the wrong model:

$$
D_{\mathrm{KL}}(P \| Q) = \sum_i P(i) \log \frac{P(i)}{Q(i)}.
$$

Think of $D_{\mathrm{KL}}(P \| Q)$ as the "extra surprise tax" you pay every time you use model $Q$ when reality follows $P$. Using the wrong model always costs you — never the other way around.

If your model $Q$ matches reality $P$ perfectly, there's no extra surprise: $D_{\mathrm{KL}} = 0$. If your model assigns low probability to events that actually happen often, you're constantly caught off guard — $D_{\mathrm{KL}}$ is large.

Three things to remember:

* $D_{\mathrm{KL}} = 0$ *only* when the distributions match exactly
* It's always non-negative (you can't be *less* surprised by using the wrong model)
* KL divergence is generally **asymmetric**. For discrete distributions, $D_{\mathrm{KL}}(P\Vert Q)$ is infinite if any outcome has $P(x)>0$ and $Q(x)=0$. An outcome with $P(x)=0$ contributes zero.

[[simulation kl-divergence]]

[[simulation entropy-kl-calculator]]

---

## Why This Matters for Inverse Problems

These aren't abstract mathematical toys. They connect directly to every concept in this course.

### Measuring what the data taught you

Remember the [Bayesian framework](./bayesian-inversion)? You start with a prior, collect data, and get a posterior. The KL divergence between posterior and prior —

$$
D_{\mathrm{KL}}(\text{posterior} \| \text{prior})
$$

— measures exactly how much the data changed your beliefs. Large value: the data was highly informative, you learned a lot. Small value: the data told you nothing you didn't already know. This is the quantitative answer to "was the experiment worth running?"

### Why we regularize (the deep reason)

Regularization is about controlling how much information you extract from the data.

**Weak regularization** can let a fit track measurement noise. Low posterior entropy alone does not establish that the fit is accurate.

**Strong regularization** can suppress real structure. A tight prior may have low entropy even when the data contribute little information.

Assess regularization against known synthetic models or held-out measurements. Information gain alone cannot diagnose overfitting.

---

## Information gain in inversion

A [prior](./bayesian-inversion) specifies uncertainty before measurement. [Posterior samples](./monte-carlo-methods) describe what remains after conditioning on data. Averaging the posterior-to-prior KL divergence over possible observations gives the expected information gain of an experiment.

## Questions
1. A fair six-sided die has Shannon entropy $H = \log 6$. A loaded die that always lands on 4 has $H = 0$. What is the entropy of a die that lands on 4 with probability 0.9 and on each other face with probability 0.02? Is this closer to the fair or the loaded die, and does that match your intuition?
2. Explain in words why $D_{\mathrm{KL}}(P \| Q) \neq D_{\mathrm{KL}}(Q \| P)$. Give a concrete example of two distributions where the asymmetry is large and explain what makes it so.
3. If the KL divergence from posterior to prior is nearly zero after running an inversion, what does this tell you about the experiment? List two different causes that could produce this result and explain how you would distinguish between them.

## Challenge

Design an "experiment value" calculator for a simple linear inverse problem $\mathbf{d} = \mathbf{Gm} + \boldsymbol{\eta}$. Before collecting data, use the prior $p(\mathbf{m})$ and the noise model to compute the expected KL divergence from the posterior to the prior — this is the expected information gain. Implement this for a 1D deconvolution problem as a function of the number of observations $N$ and the noise level $\sigma$. Plot expected information gain vs. $N$ and vs. $\sigma$. At what point does adding more data yield diminishing returns — and how does this threshold shift as you change the regularization strength? Does the optimal regularization (in the sense of maximizing genuine information gain while penalizing overfitting) correspond to the L-curve corner from the very first lesson?
