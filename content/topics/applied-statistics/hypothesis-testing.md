# Hypothesis Testing and Limits

Two detectors disagree by one count on average. Is that a large discrepancy? If their readings usually vary by ten counts, you might shrug. If they usually vary by a tenth of a count, you'd check the calibration.

## The Logic of Hypothesis Testing

A hypothesis test asks whether the data are compatible with a specified null model. Failing to reject that model leaves other explanations open.

The **null hypothesis** $H_0$ specifies the reference model. The **alternative** $H_1$ defines the departures of interest.

The **p-value** is the probability, under the null model, of a test statistic at least as extreme as the observed value in the direction specified by the test.

Reject $H_0$ when the p-value falls below the prespecified significance level $\alpha$.

## The Testing Toolkit

### One-Sample Z Test

Suppose the readings are independent and normally distributed, with known standard deviation $\sigma$. To test the null hypothesis $\mu=100$ against an increase, choose a one-sided significance level of 0.05 before looking at the data. Under the null,

$$
Z=\frac{\bar x-100}{\sigma/\sqrt n}
$$

has a standard normal distribution. Only 5% of that distribution lies above about 1.645. That gives you the rejection threshold for this particular test.

### Comparing two samples

The two-sample **t-test** below estimates a shared variance from two independent groups. For normally distributed observations with equal population variances, the pooled estimate and test statistic are

$$
\begin{aligned}
s_p^2&=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2},\\
t&=\frac{\bar x_1-\bar x_2}{s_p\sqrt{1/n_1+1/n_2}}.
\end{aligned}
$$

*The denominator is the standard error of the difference.* Under equal means, $t$ follows a Student distribution with $n_1+n_2-2$ degrees of freedom.

With the default groups, the means are 3 and 4. Each sample variance is 2.5, so the standard error is 1 and $t=-1$. Replace Group 2 with `4, 5, 6, 7, 8`. Can you explain why the standard error stays the same while $t$ becomes $-3$?

[[simulation applied-stats-sim-4]]

### Non-Parametric Tests

The **Kolmogorov–Smirnov test** measures the largest gap between a sample's cumulative distribution and a specified continuous reference distribution.

A **runs test** counts consecutive stretches of the same sign. Long clusters or unusually frequent alternation can be evidence against random ordering. For example, the signs $+,+,-,-,+$ form three runs.

In the residual plot, hold Noise at 0.5 and increase Curvature from 0 to 0.3. Look at the signs near both ends and compare them with the middle. Fitting a straight line to a curve can leave a visible pattern even when the residuals average to zero.

[[simulation residual-pattern]]

## Comparing Models: The Likelihood Ratio Test

Often you want to compare two models: does adding a parameter significantly improve the fit?

$$
d = -2\ln\frac{\mathcal{L}_\text{null}}{\mathcal{L}_\text{alt}} = -2\ln(\mathcal{L}_\text{null}) + 2\ln(\mathcal{L}_\text{alt})
$$

For nested models under $H_0$, the likelihood-ratio statistic is asymptotically $\chi^2$ with degrees of freedom equal to the difference in parameter counts, assuming regularity and an interior null parameter.

## Confidence Intervals

A p-value measures incompatibility with a specified model. An interval also indicates effect size and precision.

A procedure with 95% coverage produces intervals containing the true parameter in 95% of repeated experiments under its assumptions.

A two-sided 5% test rejects values outside the corresponding 95% confidence interval obtained by inverting that test.

## A Warning: Simpson's Paradox

Two algorithms solve easy and hard problems. On easy cases A solves 9 of 10 and B solves 80 of 100. On hard cases A solves 30 of 100 and B solves 2 of 10. A wins in each category. Yet overall A solves only 39 of 110 while B solves 82 of 110. How did B win?

A saw mostly hard problems and B saw mostly easy ones. The pooled rates answer a question about each algorithm's actual workload. For a fair comparison on a common workload, give both algorithms the same mix of cases.

## Big Ideas

* A p-value describes how unusual a statistic would be under a specified model. It gives no probability for the model itself.
* The same mean difference can be compelling or unremarkable depending on the standard error.
* Changing the mix of groups can reverse an aggregate comparison.

## What Comes Next

[Experimental design](./design-of-experiments) asks how to arrange a comparison so that differences in workload, location or timing don't get mistaken for a treatment effect.

## Check Your Understanding

1. You get $p = 0.04$. A colleague says "4% chance the null is true." Why is this wrong, and what's the correct interpretation?
2. You build a 95% CI from 12.3 to 18.7. "So the true value is almost certainly in there?" How do you answer correctly?
3. A study combining two hospitals finds Drug A beats Drug B. Broken down by severity, Drug B wins in both categories. What's happening?

## Challenge

You test a new fertilizer on 30 plots (15 treatment, 15 control). Mean yield difference: 8 kg/plot, pooled SD: 15 kg/plot. Set up the two-sample t-test, compute the t-statistic, and check significance at $\alpha = 0.05$. Then: you learn the 30 plots were split across two farms with very different soil. How might this affect your conclusion? What design feature would fix this?
