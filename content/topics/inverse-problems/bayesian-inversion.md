# Bayesian Inversion — Why Regularization Works

A prior makes the preferences in [regularization](./regularization) explicit. The likelihood updates those preferences using the measurements.

## Regularization as a Gaussian Prior

The Tikhonov objective

$$
E_\epsilon(\mathbf{m}) = \|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2
$$

is equivalent to maximizing the following posterior density up to normalization.

$$
p(\mathbf m\mid\mathbf d)\propto\rho_m(\mathbf m)L(\mathbf m),\qquad L(\mathbf m)=p(\mathbf d\mid\mathbf m).
$$

Assume independent Gaussian noise with covariance $\sigma_d^2 I$ and a zero-mean Gaussian prior with covariance $\sigma_m^2 I$. Multiplying the negative log posterior by $2\sigma_d^2$ and dropping constants gives the stated objective with $\epsilon=\sigma_d/\sigma_m$.

Compare the prior and posterior widths. In one dimension, independent Gaussian precisions add.

[[simulation prior-likelihood-posterior]]

[[simulation posterior-walker-arena]]

---

## Weighted Formulation: Data and Model Covariance

The basic Tikhonov formulation assumes all data points have equal uncertainty and the model is isotropically smooth. In the real world? Never.

Some seismometers are more precise than others. Some model parameters are better constrained by geology than others. To handle this, introduce **data covariance** $\mathbf{C}_D$ and **model covariance** $\mathbf{C}_M$:

$$
\mathbf{V}^T\mathbf{V} = \mathbf{C}_D^{-1}, \qquad \mathbf{W}^T\mathbf{W} = \mathbf{C}_M^{-1}.
$$

Transform to "whitened" variables:

$$
\bar{\mathbf{d}} = \mathbf{Vd}, \qquad \bar{\mathbf{m}} = \mathbf{Wm}, \qquad \bar{\mathbf{G}} = \mathbf{VGW}^{-1}.
$$

Now solve the standard Tikhonov problem in these new variables. The effect: noisy data points get downweighted automatically. Model parameters with strong prior constraints are penalized more heavily.

Notice what we just did — we turned our beliefs about noise and about geology into two simple matrices. That's the whole game of science: turn intuition into numbers, then let the numbers argue with the data.

---

## The Linear-Gaussian Closed Form

For a linear forward model, a zero-mean Gaussian prior and independent Gaussian noise, the posterior is Gaussian. Its covariance $C$ and mean $\hat m$ satisfy

$$
C^{-1}=G^T C_D^{-1}G+C_M^{-1},\qquad \hat m=C G^T C_D^{-1}d.
$$

The mean is also the mode. With the measurement geometry and covariances fixed, the observed data shift the mean without changing $C$. This lets us compare uncertainty in a chosen model quantity before collecting the data.

---

## From Point Estimates to Posterior Exploration

So far, we've been finding the *peak* of the posterior — the single most probable model. That's useful, but it's not the whole story.

Think about it. The Earth doesn't care which of ten different fault geometries you pick — they all wiggle the surface the same way. So the answer isn't a single line on a map; it's a whole cloud of possible lines. That cloud *is* the real answer.

When the posterior is complex — multimodal (several distinct peaks), asymmetric (skewed to one side), or high-dimensional (hundreds of parameters) — the point estimate misses crucial structure. You need to explore the full distribution.

How much did the data actually narrow down the possibilities? That's something we can quantify with information theory — the tools in the [information and entropy lesson](./information-entropy). But to actually *explore* the posterior, we need sampling methods.

This is exactly what [Monte Carlo methods](./monte-carlo-methods) give us: instead of finding one best answer, we generate thousands of plausible models, weighted by how well they explain the data. The spread of those models tells you what you know and what you don't.

But before we sample — we need to scale up. When the model has millions of parameters, the Tikhonov formula is too expensive. [Iterative Methods](./tikhonov) shows how to find the MAP estimate without ever building the full matrix.

---

Large linear inverse problems can use products with $\mathbf{G}$ and $\mathbf{G}^T$ instead of storing a dense normal matrix.

## Questions
1. Show explicitly why minimizing the Tikhonov objective $\|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2$ is equivalent to maximizing a posterior probability with a zero-mean Gaussian prior on $\mathbf{m}$ and Gaussian noise on $\mathbf{d}$. What assumptions are required?
2. In the weighted formulation, why is it important to whiten the data before solving the standard Tikhonov problem? What goes wrong if you ignore the off-diagonal structure in $\mathbf{C}_D$?
3. The posterior distribution over a model with a million parameters cannot be visualized directly. How would you extract useful scientific conclusions from it?
