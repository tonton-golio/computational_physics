# Chi-Square Method

Do the residuals of a fitted line agree with the reported measurement uncertainties?

## Linear Regression

For a straight line with additive noise,

$$
y = \beta_0 + \beta_1 x + \epsilon
$$

Ordinary least squares weights observations equally. Independent measurements with unequal variances call for inverse-variance weighting.

[[simulation applied-stats-sim-1]]

## The Chi-Square Statistic

Remember the likelihood function from [probability density functions](./probability-density-functions)? For Gaussian errors, maximizing the likelihood is the same as minimizing this:

$$
\chi^2(\theta) = \sum_i^N \frac{(y_i - f(x_i,\theta))^2}{\sigma_i^2}
$$

Each residual is weighted by the measurement's precision. Precise measurements (small $\sigma_i$) pull hard; noisy ones whisper. This isn't a coincidence -- if each $y_i$ is Gaussian with mean $f(x_i, \theta)$, then $-2\ln\mathcal{L} = \chi^2 + \text{const}$. Chi-square and MLE are two faces of one coin.

Degrees of freedom:

$$
N_\text{dof} = N_\text{samples} - N_\text{fit parameters}
$$

### Interpreting the Fit

For a correct full-rank linear model with independent Gaussian errors of known variance, the minimized statistic has a $\chi^2_\nu$ distribution with $\nu=N-p$ degrees of freedom. The reduced statistic has mean 1 and standard deviation $\sqrt{2/\nu}$.

Large values can signal model error or underestimated uncertainty. Small values can reflect overestimated uncertainty or correlations.

If errors are large, different models all fit similarly -- the data can't distinguish them. With small, precise errors, even slight model defects produce large $\chi^2$. That's a feature: better data demands better models.

Plot the **residuals** $(y_i - f(x_i, \theta))/\sigma_i$. They should scatter like a standard normal (mean 0, SD 1) with no visible pattern. A trend in the residuals is your early warning system -- the model is missing something.

```python
chi2_prob = stats.chi2.sf(chi2_value, N_dof)
```

Note: the weighted mean from [introduction](./introduction-concepts) is just fitting a constant to data -- a special case of chi-square fitting.

### Chi-Square for Binned Data

For large datasets, bin into a histogram:

$$
\chi^2 = \sum_{i\in \text{bins}} \frac{(O_i-E_i)^2}{E_i}
$$

Here $O_i$ is the observed count and $E_i$ the expected count. Retain zero observations with positive expectation. For sparse data consider a Poisson likelihood.

### Why Chi-Square Is Powerful

[[simulation applied-stats-sim-5]]

Near the minimum, the $\chi^2$ surface is a bowl. The curvature of that bowl directly gives you parameter uncertainties. Steep, narrow bowl = tight constraint. Shallow, wide bowl = large uncertainty.

### Uncertainties in $x$

If both $x$ and $y$ have errors, iterate: fit without $x$ errors first, then fold them in:

$$
\sigma_{y_i}^{\text{new}} = \sqrt{\sigma_{y_i}^2 + \left( \frac{\partial y}{\partial x}\bigg|_{x_i} \sigma_{x_i} \right)^2}
$$

Iterate until the parameter estimates stabilize.

### Reporting Errors

Distinguish **statistical** (shrinks with more data) from **systematic** (doesn't):

$$
a = (0.24 \pm 0.05_\text{stat} \pm 0.07_\text{syst}) \times 10^4 \; \text{kg}
$$

> **Check.** How does doubling one measurement’s uncertainty change its weight?

## Key results

* For Gaussian errors with fixed covariance, minimizing the covariance-weighted $\chi^2$ maximizes likelihood.
* A reduced statistic near one is compatible with the assumed errors. Inspect the residuals for structure.
* Precise measurements don't just give better answers -- they demand better models.
* Residuals are not a formality: patterns tell you the model is missing something, even when overall $\chi^2$ looks fine.

## Questions

1. You fit a line to 20 points (2 parameters) and get $\chi^2 = 36$. Good fit? Compute the reduced chi-squared and explain.
2. A fit gives $\chi^2_\nu = 0.3$. "Great fit -- even better than expected!" What does this actually suggest?
3. Residuals show a clear sinusoidal pattern, but $\chi^2/N_\text{dof} \approx 1$. What's happening?

## Challenge

Two datasets measure the same quantity. Dataset A: 50 precise measurements ($\sigma_i \approx 0.1$). Dataset B: 200 less precise ($\sigma_i \approx 1.0$). Same linear model for both. Which fit has more degrees of freedom? Which is more likely to reveal model defects? If both give $\chi^2_\nu \approx 1$, does that mean the model is equally good for both?
