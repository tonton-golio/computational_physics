# Chi-Square Method

Do the residuals of a fitted line agree with the reported measurement uncertainties?

## Linear Regression

For a straight line with additive noise,

$$
y = \beta_0 + \beta_1 x + \epsilon
$$

Ordinary least squares weights observations equally. Independent measurements with unequal variances call for inverse-variance weighting.

Here the simulated line is $y=2+1.5x$ plus independent Gaussian scatter of standard deviation $\sigma$. Keep 20 points and raise the noise from 0.5 to 2. The cloud widens. Should the reported chi-square grow by a factor of 16? The simulation generates fresh data as you move the sliders, so try a few runs.

[[simulation applied-stats-sim-1]]

## The Chi-Square Statistic

Remember the likelihood function from [probability density functions](./probability-density-functions)? For independent Gaussian errors with known fixed variances, maximizing the likelihood is the same as minimizing this:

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

With 20 points, fitting a slope and intercept leaves 18 degrees of freedom. Expect $\chi^2$ around 18, with standard deviation $\sqrt{36}=6$. Increasing the noise also increases the denominator of each term. The expected statistic stays put even as the fitted slope becomes less certain.

Plot $(y_i-f(x_i,\hat\theta))/\sigma_i$ against $x_i$. Look for bends or long stretches with the same sign. Fitting the line imposes constraints on these residuals, so they can be correlated even when the original errors are independent.

For an observed value of 36, calculate the upper-tail probability under the assumed model.

```python
from scipy import stats

chi2_prob = stats.chi2.sf(36, df=18)
```

Note: the weighted mean from [introduction](./introduction-concepts) is just fitting a constant to data -- a special case of chi-square fitting.

### Chi-Square for Binned Data

For large datasets, bin into a histogram:

$$
\chi^2 = \sum_{i\in \text{bins}} \frac{(O_i-E_i)^2}{E_i}
$$

Here $O_i$ is the observed count and $E_i$ the expected count. Retain zero observations with positive expectation. For sparse data consider a Poisson likelihood.

### Searching a grid of slopes and intercepts

The next simulation scans possible lines $y=ax+b$. The underlying line has $a=2$ and $b=4$, with independent errors of standard deviation 0.3. Keep **Seed** and **Data Points** fixed, then raise **Resolution** from 10 to 80. The grid gets finer while the observed points stay fixed. Does the best pair move?

[[simulation applied-stats-sim-5]]

You can check the numbers using $\mathrm{RMSE}=0.3\sqrt{\chi^2/N}$, since the root mean squared error puts the residuals back in the units of $y$. A finer grid can locate a minimum more precisely. It cannot narrow the statistical uncertainty in the data. Change the seed at high resolution to see the variation from sample to sample.

### Uncertainties in $x$

If both $x$ and $y$ have errors, iterate: fit without $x$ errors first, then fold them in:

$$
\sigma_{y_i}^{\text{new}} = \sqrt{\sigma_{y_i}^2 + \left( \frac{\partial y}{\partial x}\bigg|_{x_i} \sigma_{x_i} \right)^2}
$$

This first-order approximation assumes small independent errors in the two coordinates. For large uncertainties in $x$, model the measurement process in both coordinates.

### Reporting Errors

Distinguish **statistical** (shrinks with more data) from **systematic** (doesn't):

$$
a = (0.24 \pm 0.05_\text{stat} \pm 0.07_\text{syst}) \times 10^4 \; \text{kg}
$$

> **Check.** How does doubling one measurement’s uncertainty change its weight?

## Big Ideas

* For Gaussian errors with fixed covariance, minimizing the covariance-weighted $\chi^2$ maximizes likelihood.
* A reduced statistic near one is compatible with the assumed errors. Inspect the residuals for structure.
* Precise measurements don't just give better answers -- they demand better models.
* Residuals are not a formality: patterns tell you the model is missing something, even when overall $\chi^2$ looks fine.

## What Comes Next

[Hypothesis testing](./hypothesis-testing) turns the tail probability into a decision rule. How often would that rule reject a model even when it is correct?

## Check Your Understanding

1. You fit a line to 20 points (2 parameters) and get $\chi^2 = 36$. Good fit? Compute the reduced chi-squared and explain.
2. A fit gives $\chi^2_\nu = 0.3$. "Great fit -- even better than expected!" What does this actually suggest?
3. Residuals show a clear sinusoidal pattern, but $\chi^2/N_\text{dof} \approx 1$. What's happening?

## Challenge

Two datasets measure the same quantity. Dataset A: 50 precise measurements ($\sigma_i \approx 0.1$). Dataset B: 200 less precise ($\sigma_i \approx 1.0$). Same linear model for both. Which fit has more degrees of freedom? Which is more likely to reveal model defects? If both give $\chi^2_\nu \approx 1$, does that mean the model is equally good for both?
