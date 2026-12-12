# Random Effects and Mixed Models

Suppose five laboratories each measure the same physical constant four times. You have 20 numbers, but only five instrument calibrations. Would a fifth reading from the first lab tell you as much as the first reading from a new lab?

## Fixed and random effects

A **fixed effect** can represent the difference between two measurement methods you want to compare. A **random effect** can represent the offset of each lab from a population of labs. Readings from one lab share an offset even when their individual measurement errors are independent.

Treating those readings as independent is **pseudoreplication**. It can make the estimated uncertainty of the overall mean too small.

## The Mixed-Effects Model

A mixed model contains both fixed and random effects. The simplest version:

$$
Y_{ij} = \mu + \beta x_{ij} + u_i + \varepsilon_{ij},
$$

where $\beta$ is a fixed effect (the method comparison), $u_i \sim \mathcal{N}(0, \sigma_u^2)$ is a random intercept for group $i$ (each group starts at a different baseline), and $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma_\varepsilon^2)$ is residual error.

Assume lab offsets are independent and the individual errors are independent of one another and of all offsets. Two readings in the same lab share $u_i$, giving covariance $\sigma_u^2$. Readings from different labs have covariance zero.

## Intraclass Correlation Coefficient (ICC)

How similar are observations within a group compared to across groups?

$$
\text{ICC} = \frac{\sigma_u^2}{\sigma_u^2 + \sigma_\varepsilon^2}
$$

Suppose $k$ labs each make $m$ readings with the same method. Averaging over all observations gives each lab offset weight $1/k$ and each individual error weight $1/(km)$. The variance is therefore

$$
\operatorname{Var}(\bar Y)=\frac{\sigma_u^2}{k}+\frac{\sigma_\varepsilon^2}{km}.
$$

*More readings in each lab shrink only the second term.* Compared with $km$ independent measurements of the same marginal variance, the variance is inflated by a factor $1+(m-1)\mathrm{ICC}$. For four readings per lab and an ICC of 0.5, the factor is 2.5. The 20 readings give the same precision for this mean as 8 independent ones.

## Variance Components

When all factors are random:

$$
Y_{ijk} = \mu + a_i + b_{j(i)} + \varepsilon_{ijk},
$$

where $a_i \sim \mathcal{N}(0, \sigma_a^2)$ and $b_{j(i)} \sim \mathcal{N}(0, \sigma_b^2)$ are nested random effects.

### Estimating with REML

**Restricted maximum likelihood** (REML) estimates variance components from contrasts that remove the fixed effects. In the simplest model with just an unknown mean and independent Gaussian errors, REML divides the residual sum of squares by $n-1$, recovering the usual sample variance. More complicated models need their own analysis.

### An independent baseline

The simulation below fits a single Gaussian to independent draws. Keep the true standard deviation at 1 and compare sample sizes 30 and 120. Change the seed several times and watch how much the fitted mean moves. With independent data, quadrupling the sample size halves the standard error.

[[simulation applied-stats-sim-6]]

Now imagine that all 120 measurements came from the same instrument. A shared shift moves the whole histogram together. Its width alone cannot tell you the variance of that shift across instruments.

## Big Ideas

* What counts as an independent replicate depends on how the data were collected.
* The effect of within-group correlation depends on group size. Even a small correlation can matter in a large group.

## What Comes Next

[Longitudinal data](./longitudinal-data) adds a time axis. Observations of the same subject can share a baseline and also depend on how far apart the visits were.

## Check Your Understanding

1. A drug study uses 5 hospitals, 30 patients each. The 150 patients are analyzed as independent. Why is this wrong? What's the effective sample size if ICC = 0.20?
2. In what sense is REML doing the same thing as Bessel's correction?
3. You fit a random-intercept model and find $\sigma_u^2 \approx 0$. What does this tell you?

## Challenge

A cognitive training study: 8 participants, each completing the program twice (with and without feedback), 16 observations total. The researcher runs a paired t-test. But if the program runs in two cohorts (4 participants each) with substantial within-cohort correlation, how does this change things? Write the mixed model, identify fixed and random effects, and explain what the ICC would tell you.
