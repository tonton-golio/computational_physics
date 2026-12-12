# Introduction and General Concepts

You time a pendulum five times and get 2.0, 2.1, 2.0, 1.9 and 4.0 seconds. The mean is 2.4 seconds. Did the pendulum slow down, or did you count two swings on the last trial? Before choosing an average, ask what could have produced each reading.

## Measures of central tendency

The **arithmetic mean** gives every observation equal weight:

$$
\bar{x}=\frac{1}{N}\sum_{i=1}^{N}x_i.
$$

The **median** is the middle ordered value, or the average of the two middle values for even $N$. A single extreme value can move the mean arbitrarily far while barely changing the median. The **mode** is the most frequent value. For continuous samples, the peak of a histogram estimates it and depends on the bin width.

Start with **Skewness** at zero. Then raise it to 2. The simulation keeps the population mean at 5. Watch the median and the tallest bar shift as a few large observations carry more of the total.

[[simulation which-average]]

Use the **geometric mean** for positive multiplicative factors. Taking logs converts products into sums and avoids forming a large product directly:

$$
\bar{x}_{\mathrm{geo}}=\left(\prod_{i=1}^N x_i\right)^{1/N}
=\exp\left(\frac{1}{N}\sum_{i=1}^N\log x_i\right).
$$

The **harmonic mean** applies when each rate covers an equal amount of work or distance. Travel equal distances at 60 and 40 km/h and the average speed is $2/(1/60+1/40)=48$ km/h. Over equal times the average is 50 km/h.

A **trimmed mean** discards the same number of observations from each end of the sorted sample. The following functions take one-dimensional samples.

```python
import numpy as np

def summarize(x, k=1):
    x = np.sort(np.asarray(x, dtype=float))
    if k < 0 or 2*k >= len(x):
        raise ValueError("trim must leave at least one observation")
    return np.mean(x), np.median(x), np.mean(x[k:len(x)-k])

def geometric_mean(positive_values):
    return np.exp(np.mean(np.log(positive_values)))

def harmonic_mean(positive_rates):
    return 1 / np.mean(1 / np.asarray(positive_rates))
```

## Measuring spread

For independent draws from a population with mean $\mu$, the average squared distance from $\mu$ estimates the variance. If you estimate the mean from the same sample, the deviations sum to zero. **Bessel's correction** accounts for that lost degree of freedom:

$$
s^2=\frac{1}{N-1}\sum_{i=1}^N (x_i-\bar{x})^2.
$$

Here $s^2$ is unbiased for the population variance. Its square root $s$ gives the sample standard deviation in the units of the measurement.

## Combining measurements with different uncertainties

Suppose three independent, unbiased measurements of one length give $10.2\pm0.1$, $10.5\pm0.5$ and $10.1\pm0.2$ cm. For known standard deviations $\sigma_i$, inverse-variance weighting gives the minimum-variance linear unbiased estimate:

$$
\hat\mu=\frac{\sum_i x_i/\sigma_i^2}{\sum_i 1/\sigma_i^2},
\qquad \sigma_{\hat\mu}=\frac{1}{\sqrt{\sum_i 1/\sigma_i^2}}.
$$

Why the square? Combine two independent readings as $a x_1+(1-a)x_2$. The weights sum to one, so the estimate stays unbiased. Its variance is

$$
V(a)=a^2\sigma_1^2+(1-a)^2\sigma_2^2.
$$

At the minimum, $V'(a)=0$, giving $a\sigma_1^2=(1-a)\sigma_2^2$. The first reading gets 25 times the weight of the second because its standard deviation is five times smaller.

In the plot, make all three uncertainties 0.20 cm. The two means should coincide, and the combined uncertainty should be $0.20/\sqrt3\approx0.115$ cm. Then halve only the second uncertainty. Which way does the solid line move?

[[simulation weighted-mean]]

## Covariance and correlation

**Covariance** measures how two variables deviate together from their means. Dividing by their standard deviations gives the dimensionless **Pearson correlation**:

$$
V_{xy}=E[(X-\mu_x)(Y-\mu_y)], \qquad
\rho_{xy}=\frac{V_{xy}}{\sigma_x\sigma_y}.
$$

For nonzero, finite variances, $-1\leq\rho_{xy}\leq1$. A value of zero rules out linear correlation but allows strong dependence. For example, take $X$ uniform on $[-1,1]$ and $Y=X^2$. Symmetry gives $E[X]=E[X^3]=0$, so the covariance vanishes even though $X$ determines $Y$.

**Spearman correlation** applies Pearson correlation to ranks and measures monotonic association. A scatter plot can reveal a curved or nonmonotonic relationship that either coefficient misses. Mutual information and distance correlation can detect more general dependence.

## Big Ideas

* The mean uses every value. The median depends on rank. A long tail can pull them apart.
* Inverse-variance weights reward precision, but a shared calibration shift moves every weighted average by that same amount.

## What Comes Next

[Probability density functions](./probability-density-functions) describe the whole distribution behind a set of readings. They let you ask how often a value far from the center should occur.

## Check Your Understanding

1. A commute survey includes a few trips lasting three hours. Which average answers “How long does a typical commuter travel?” Which one gives total travel time divided by the number of commuters?
2. Two samples have the same mean and standard deviation. Sketch two different histograms consistent with those summaries.
3. How does doubling one reading's standard uncertainty change its weight in the combined estimate?

## Challenge

Give each of three independent measurements a standard deviation of 0.20 cm. Add the same random calibration offset to all three readings in each trial, with standard deviation 0.10 cm. Simulate many trials. How does the spread of the mean compare with the uncertainty predicted by the independent formula? Repeat with 30 readings sharing one offset.
