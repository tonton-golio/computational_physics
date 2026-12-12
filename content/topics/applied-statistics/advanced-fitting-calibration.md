# Advanced Fitting and Calibration

A detector records a narrow peak above a slowly changing background. Raise the assumed background and the peak immediately looks smaller. How much of the apparent precision in the peak height comes from treating that background as known?

## Multi-Component Models

Many measurements involve **signal plus background**:

$$
f(x; \boldsymbol{\theta}) = S(x; \boldsymbol{\theta}_S) + B(x; \boldsymbol{\theta}_B)
$$

Think of hearing a conversation in a noisy room. Model both the conversation and the noise simultaneously. Model the noise poorly, and it leaks into your signal estimate.

If an independent measurement constrains the background, include its likelihood alongside the signal measurement. Then a candidate background must explain both data sets.

## Profile Likelihood

Some parameters are interesting (signal strength, a physical constant). Others are nuisance -- things you must account for but don't care about. You want confidence intervals on the interesting ones that honestly reflect uncertainty in the nuisance ones.

The **profile likelihood** handles this. For each value of the interesting parameter, ask: "what's the *best* the model can do if I freely adjust everything else?" Trace out a curve of best-case likelihoods. That curve gives you confidence intervals:

$$
L_p(\boldsymbol{\psi}) = \max_{\boldsymbol{\lambda}} L(\boldsymbol{\psi}, \boldsymbol{\lambda})
$$

The plot below uses a Gaussian model with unknown mean $\mu$ and standard deviation $\sigma$. For each trial mean the fit chooses the width that maximizes the likelihood,

$$
\hat\sigma^2(\mu)=\frac{1}{n}\sum_i(x_i-\mu)^2.
$$

Moving $\mu$ away from the sample mean increases this fitted variance. The model can partly accommodate a poor guess by making the distribution wider. The width costs likelihood too, because spreading out the density lowers its peak.

Compare **Number of data points** at 20 and 80. The plot measures how far the log likelihood falls from its best value. Look at where the curve crosses 1 and 3.84. Which interval is wider? How does each width change with sample size?

[[simulation profile-likelihood]]

Under the regularity conditions for Wilks’ theorem, an approximate $100(1-\alpha)\%$ confidence region for $k$ parameters uses the $1-\alpha$ quantile.

$$
-2 \ln \frac{L_p(\boldsymbol{\psi})}{L_p(\hat{\boldsymbol{\psi}})} \leq \chi^2_{k,1-\alpha}
$$

Profiling refits nuisance parameters at each trial value. Marginalization integrates over them. In the Gaussian approximation, the diagonal of the full covariance matrix already gives the marginal variances.

## Goodness of Fit

After fitting, ask: does the model actually describe the data? The reduced chi-squared $\chi^2_\nu = \chi^2/(n-p)$ should be around 1. Much larger means wrong model or underestimated errors. Much smaller means overestimated errors.

## Model Comparison

Adding parameters to a nested model cannot decrease the maximized likelihood. To compare models on the same data, penalize the parameter count.

The **likelihood-ratio test** compares nested models. Under a regular interior null, $-2\ln(L_0/L_1)$ is asymptotically chi-squared with degrees of freedom equal to the difference in dimensions.

For non-nested models, **information criteria**:

$$
\text{AIC} = -2\ln L + 2p, \qquad \text{BIC} = -2\ln L + p\ln n
$$

Lower is better. BIC penalizes complexity harder and favors simpler models for large datasets.

## Calibration

All fitting assumes you know the relationship between instrument reading and physical quantity. **Calibration** establishes it:

1. Measure known standards spanning the range.
2. Fit the calibration curve: $R = g(S; \boldsymbol{\theta})$.
3. Invert for unknowns.
4. Propagate uncertainties from both measurement and calibration.

## Control Channels

How do you pin down the background without contaminating the signal? Use data regions where signal is absent but background is present:

$$
L_{\text{total}} = L_{\text{signal}}(\boldsymbol{\theta}_S, \boldsymbol{\theta}_B) \times L_{\text{control}}(\boldsymbol{\theta}_B)
$$

It's like recording room noise in an empty room, then using that when you try to hear the conversation. Standard in particle physics, astrophysics, medical imaging.

## Systematic Uncertainties

A shared calibration offset can persist through thousands of readings. An independent calibration experiment can reduce its uncertainty. For independent Gaussian calibration readings $\hat\lambda_k$ with known standard deviations $\sigma_{\lambda_k}$, the joint fit uses

$$
-2\ln L_{\text{constrained}} = -2\ln L(\boldsymbol{\theta}, \boldsymbol{\lambda}) + \sum_k \frac{(\lambda_k - \hat{\lambda}_k)^2}{\sigma_{\lambda_k}^2}
$$

Each extra term measures the disagreement with a calibration reading. A Gaussian prior can produce the same quadratic expression. The distinction lies in what varies across repetitions. A new calibration experiment produces new observations, while a prior represents a distribution over parameter values.

## Big Ideas

* Profiling lets other parameters adjust to each proposed signal value. Holding them fixed can make an interval too narrow.
* Near a quadratic optimum, the inverse Hessian of the full negative log likelihood already reflects correlations. Profiling also reveals asymmetry away from the optimum.
* A control measurement can constrain the background even when it contains no signal.

## What Comes Next

[Machine learning and data analysis](./machine-learning-data-analysis) asks a different question about model complexity. What happens to your predictions on measurements the model has never seen?

## Check Your Understanding

1. Why might fixing the background at its best value give a narrower interval for the signal than profiling it? When could the two intervals agree?
2. Model A: 3 parameters, $\ln L = -120$. Model B: 5 parameters, $\ln L = -118$. Compute AIC for both. Which wins? Does BIC with $n = 200$ agree?
3. $\chi^2_\nu = 0.6$. Good? What might cause reduced chi-squared significantly below 1?

## Challenge

You're searching for a narrow signal peak in a spectrum with a polynomial background. Signal: Gaussian with known width, unknown amplitude and position. Background: second-degree polynomial. Describe: (a) likelihood setup and signal-background decomposition, (b) sideband constraints on the background, (c) profile likelihood for signal amplitude and uncertainty, (d) significance via likelihood ratio test. What would $\chi^2_\nu \gg 1$ say about the polynomial background?
