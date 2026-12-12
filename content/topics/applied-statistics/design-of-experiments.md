# Basic Design of Experiments

Experimental design determines which effects the data can distinguish and how precisely we can estimate them.

## Principles of Experimental Design

* **Randomization**: Randomly assign units to treatments. Without it, apparent effects might just reflect pre-existing differences. Use a random number generator -- human "random" assignment is notoriously non-random.
* **Replication**: Repeat measurements to estimate variability. One measurement tells you nothing about reliability.
* **Blocking**: Group units by a known source of variability to reduce noise. Think of it as neutralizing a nuisance variable before it contaminates your results.

## Completely Randomized Design (CRD)

Assign all units to treatments purely at random. The model is one-way [ANOVA](./anova):

$$
Y_{ij} = \mu + \tau_i + \varepsilon_{ij}
$$

Simple to implement. But if units vary substantially (different ages, batches, instruments), within-group variance inflates and power drops. When you suspect heterogeneity, block on it.

## Randomized Block Design (RBD)

When a nuisance variable is known (batch, day, subject), blocking removes its effect from the error:

$$
Y_{ij} = \mu + \tau_i + \beta_j + \varepsilon_{ij}
$$

Each treatment appears once per block. The signal stays the same but the noise goes down.

[[simulation randomization-vs-blocking]]

In an additive complete block design with $b$ blocks, block effects use $b-1$ degrees of freedom. Blocking improves precision when it explains enough variation to offset that cost.

## Power and Sample Size

Before starting, answer the most practical question: *how many observations do I need?*

Consider two independent groups with equal variance. How many observations per group give 80% power to detect a difference of 5 units if $\sigma=12$?

For a two-sided test with equal group sizes, specify the following quantities.

* **Effect size** ($\delta = 5$ units): what you want to detect.
* **Sample size** ($n$): what you want to find.
* **Significance level** ($\alpha = 0.05$): your false-positive tolerance.
* **Variability** ($\sigma = 12$ units): the noise level.

The normal approximation gives $n\approx2(1.96+0.84)^2(12/5)^2=90.32$. Round up to **91 observations per group**. A calculation using the two-sample t distribution can require a slightly larger sample.

**Cohen's conventions** for $d = \delta/\sigma$: small ($0.2$), medium ($0.5$), large ($0.8$). These are rough benchmarks -- always think about what's scientifically meaningful in your context.

### Practical Tips

* Determine sample size *before* starting. Running until significance is a recipe for false positives.
* Use pilot studies (even 10-20 observations) to estimate $\sigma$.
* **Pre-register** your analysis plan to avoid p-hacking -- trying many analyses and reporting only the significant ones.

[[simulation interaction-surface]]

## Simpson's Paradox Revisited

We met Simpson's paradox in [hypothesis testing](./hypothesis-testing), but it's fundamentally a *design* problem. Compare two hospitals: Hospital A has higher overall survival. But A mostly treats mild cases while B takes the severe ones. Within each severity category, B actually performs better. The aggregate reverses the truth.

Randomization prevents this. If patients were randomly assigned, severity would be balanced, and the paradox couldn't arise. When you can't randomize (observational studies), you must identify and adjust for confounders -- which often means recognizing hierarchical structure. That's where [mixed models](./random-effects) come in.

## Key results

* Blocking costs almost nothing if the variable is unimportant; failing to block when it matters can ruin an entire experiment.
* For a specified test and standardized effect, the desired power and significance level determine the required sample size.
* Repeatedly testing at a fixed nominal level can inflate the false-positive rate. Plan interim analyses and adjust the stopping rule.
* Simpson's paradox is a design problem: randomization prevents it by balancing confounders.

## Questions

1. An experimenter runs a CRD with 5 treatments and 10 reps each, then realizes the experiment ran over 5 different days. How should this change the analysis?
2. You want to detect a 10-unit difference with $\sigma = 25$. At $\alpha = 0.05$ and 80% power, roughly how many per group? What if the effect is only 5 units?
3. A pharma company analyzes data after every 50 patients, stopping when significance is reached. Why does this inflate type I error?

## Challenge

You're comparing three teaching methods across four schools. Each school has multiple classrooms, one method per classroom. Sketch a design that accounts for: (a) students within classrooms within schools, (b) balancing methods across schools, (c) detecting a medium effect with 80% power. Identify randomization, blocking, and the unit of replication. Why would treating individual students as independent replicates be a mistake?
