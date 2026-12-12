# Econophysics

Returns can have heavy tails and periods of high volatility. The return distribution and temporal correlations measure different effects.

## Key results

* Returns can have weak autocorrelation even when their magnitudes are strongly correlated.
* Multiplicative growth depends on the mean log growth factor.
* A shared negative shock can make aggregate returns asymmetric.

## Brownian Motion and Stock Prices

In the simplest model the log price $x_t=\ln S_t$ follows a random walk. Write $R_\tau=x_{t+\tau}-x_t$. The lag-dependent variance is

$$
\operatorname{Var}(R_\tau)=\langle R_\tau^2\rangle-\langle R_\tau\rangle^2.
$$

For **geometric Brownian motion** with volatility $\sigma$, nonoverlapping log returns are independent Gaussian variables and $\operatorname{Var}(R_\tau)=\sigma^2\tau$.

The ticker names below select **simulated** drift and volatility parameters. Keep one ticker and increase **Noise Scale** from 1 to 2. That doubles $\sigma$, so at a fixed lag you expect four times the variance. Use **Re-simulate** several times. Why is the prediction harder to see at long lags?

[[simulation stock-variance]]

Two successive ten-step returns share nine increments. Even with independent steps, many of your observations contain almost the same information. A bend in one simulated variance curve can come from sampling alone.

## The Hurst Exponent

The **Hurst exponent** $H$ measures long-range dependence. For the rescaled range $R/S$ of a time series:

$$
\frac{R}{S} \sim C \, n^H.
$$

* $H = 0.5$: uncorrelated random walk.
* $H > 0.5$: **persistent** (trending). Up follows up.
* $H < 0.5$: **anti-persistent** (mean-reverting). Up follows down.

For fractional Brownian motion the graph has dimension $D=2-H$. The simulation estimates $H$ from the scaling $\operatorname{SD}(R_\tau)\propto\tau^H$.

[[simulation hurst-exponent]]

Estimated exponents depend on the sampling interval and lag range. An estimate near ½ alone does not establish independence.

## The Fear-Factor Model

Let $q$ be the probability of moving up under normal conditions. Introduce a **collective fear event** with probability $p$ that forces all stocks down simultaneously -- market panic.

For a neutral random walk:

$$
(1-p)q = p + (1-p)(1-q) \implies q = \frac{1}{2(1-p)}.
$$

A zero drift requires $p\le 1/2$. For one stock with unit up and down steps the resulting marginal distribution is symmetric. The common shock can generate negative skewness in an index of many stocks.

## Bet Hedging

Let $r_t>0$ denote a multiplicative growth factor and $\mu=\langle r_t\rangle$. For small fluctuations about $\mu$, the mean log growth is approximately

$$
\langle\ln r_t\rangle\approx \ln\mu-\frac{\operatorname{Var}(r_t)}{2\mu^2}.
$$

Jensen’s inequality gives $\exp(\langle\ln r_t\rangle)\le\mu$. The left side is the geometric mean growth factor. Variance alone does not determine it.

[[simulation bet-hedging]]

Set **Fear probability** and **Noise** to zero and **Invest fraction** to 1. With the default multipliers, a win and a loss in either order leave $1.5\times0.5=0.75$ of the starting capital. Each round is fair in arithmetic expectation, yet a typical long run shrinks. Reduce the fraction to 0.5 and work out the new two-round factor before you re-run.

## Questions

1. How can absolute returns remain correlated when signed returns have little autocorrelation?
2. Under what assumptions does the second-order approximation favor the strategy with lower variance at fixed arithmetic mean?

## Challenge

Download a real stock-index time series (e.g. S&P 500 daily closes). Compute daily log-returns $x_t = \log(S_{t+1}/S_t)$. Test the Gaussian assumption: plot the empirical distribution against a fitted Gaussian and compute the kurtosis (Gaussian has kurtosis 3). Compute the autocorrelation of $|x_t|$ at lags 1, 5, 10, 20, 50 days. Estimate the Hurst exponent of $|x_t|$ using rescaled-range analysis for window sizes $n = 10, 20, 50, 100, 200$. Compare your findings to the random-walk prediction ($H = 0.5$, kurtosis $= 3$, zero autocorrelation). What do the deviations tell you about what a realistic model needs?
