# Quantifying Noise in Gene Expression

A steady mean can hide large fluctuations. Random production and degradation events matter most when molecule counts are small.

## The central dogma, revisited

$$
\text{DNA} \xrightarrow{\text{transcription}} \text{mRNA} \xrightarrow{\text{translation}} \text{Protein}
$$

Rate equations average over discrete events. Individual reaction times fluctuate.

## Why is gene expression noisy?

The fundamental reason: **small numbers**. A typical *E. coli* cell has one or two gene copies, a handful of mRNAs, and maybe a few hundred to a few thousand proteins from each gene. With numbers this small, random fluctuations are unavoidable -- same reason flipping a coin 10 times gives a much noisier fraction of heads than flipping it 10,000 times.

This noise has real consequences. In *B. subtilis*, noisy expression of the master regulator *comK* causes a small fraction of cells to stochastically flip into competence -- a survival strategy. In any bacterial population, noise creates rare persister cells with low metabolic activity that survive antibiotics without resistance mutations.

## Stochastic simulation: the Gillespie algorithm

For a birth–death process, let $N$ be the current count. An upward jump has rate $k$ and a downward jump has rate $\gamma N$. In a short time $\Delta t$, the expected change is approximately $(k-\gamma N)\Delta t$. Averaging over many paths gives the [smooth rate equation](./differential-equations) because the rates here are linear in the count.

What sets the time of the next jump? The total rate is $a=k+\gamma N$. Until the count changes, this rate stays fixed, so the probability of *no* jump by time $t$ is $e^{-at}$. The **Gillespie algorithm** draws a waiting time from that distribution, then chooses an upward jump with probability $k/a$.

With the defaults $k=20$ and $\gamma=0.5$, the steady mean is 40. When a path hits 40, each jump direction has probability one half. The expected wait is just $1/40$ of a time unit. A flat mean can hide a lot of activity.

[[simulation gillespie-trajectory]]

Change **Seed** and follow a single path near the end. Does it settle permanently at 40? The smooth ODE mean stays put as you change the seed because it averages over all possible paths.

## Measuring the noise

To see noise in action, biologists fuse a **reporter protein** like GFP to a gene of interest. The brighter the cell, the more protein.

* **Bulk measurement** (billions of cells): you see the average. Smooth. Boring.
* **Single-cell measurement** (microscopy or flow cytometry): you see the full distribution. And it's *wide*. Genetically identical cells can differ two-fold or even ten-fold in protein level.

Measured spread can include both real variation and instrument noise. A model of the latter helps you separate them.

## Quantifying noise: the coefficient of variation

The **coefficient of variation** (CV) measures noise as the ratio of standard deviation to mean:

$$
\eta = \frac{\sigma}{\langle N \rangle} = \frac{\sqrt{\langle (N - \langle N \rangle)^2 \rangle}}{\langle N \rangle}.
$$

> *A CV of 0.5 means the typical fluctuation is about half the mean -- that's very noisy.*

## The Fano factor

An alternative noise measure:

$$
F = \frac{\text{Var}[N]}{\langle N \rangle}.
$$

For a Poisson count with mean $\mu$, the variance is also $\mu$. This gives $F=1$ and $\eta=1/\sqrt\mu$. At a mean of 4, a typical deviation of 2 is half the mean. At a mean of 100, a deviation of 10 is only a tenth. Absolute fluctuations grow while relative fluctuations shrink.

A large Fano factor tells you the variance exceeds the Poisson prediction. It cannot identify the cause by itself. Even mixing two Poisson populations with different means can give $F>1$.

Can a count fluctuate *less* than a Poisson variable? Suppose each of $n$ molecules independently enters one daughter cell with probability $p$. That cell receives a binomial count with variance $np(1-p)$, so $F=1-p$.

[[simulation binomial-poisson-comparison]]

Hold $\lambda=np$ at 6. With 10 trials, $p=0.6$ and the variance is only 2.4. Raise **n** to 200. The variance climbs to 5.82 while the mean stays fixed. Look at the tails to see why the Poisson approximation works better when each individual event is rare.

## Decomposing noise: the Elowitz experiment

Here's one of the cleverest experiments in modern biology. In 2002, Elowitz and colleagues asked: is the noise from individual gene copies firing randomly (**intrinsic**), or from cell-to-cell variation in shared resources like ribosomes (**extrinsic**)?

The trick: put two *different-colored* reporters (CFP and YFP) under *identical* promoters in the same cell. If noise is all extrinsic, both colors go up and down together -- every cell lands on the diagonal. If noise is intrinsic, the colors fluctuate independently -- cells scatter off the diagonal.

For matched reporters with equal means and variances, assume their fluctuations are independent once you account for the shared cell state. Their covariance then measures the shared variation. Subtracting the signals cancels that shared part.

$$
\eta_{\mathrm{total}}^2 = \eta_{\mathrm{int}}^2 + \eta_{\mathrm{ext}}^2.
$$

**Extrinsic noise** (correlated):

$$
\eta_{\mathrm{ext}}^2 = \frac{\langle N^{(1)} N^{(2)} \rangle - \langle N^{(1)} \rangle \langle N^{(2)} \rangle}{\langle N^{(1)} \rangle \langle N^{(2)} \rangle}.
$$

**Intrinsic noise** (uncorrelated):

$$
\eta_{\mathrm{int}}^2 = \frac{\langle (N^{(1)} - N^{(2)})^2 \rangle}{2\,\langle N^{(1)} \rangle \langle N^{(2)} \rangle}.
$$

The simulation below shows a different comparison. Its first two traces are mRNA and protein counts, two successive stages with different response times. Compare how quickly their fluctuations change. Press **Re-run simulation**. Which features persist across runs? A correlation between these stages can arise simply because one drives the other, so the matched-reporter formulas above don't apply to this pair.

[[simulation gene-expression-noise]]

## Binomial partitioning at division

Another major noise source: when a cell splits, molecules are randomly distributed between daughters. If a cell has only a handful of molecules, one daughter may get most while the other gets nearly none.

In this tree each molecule independently takes the left or right branch with equal probability. After $g$ splits, one particular leaf receives each molecule with probability $2^{-g}$. With 40 molecules and 5 splits, the 32 leaves have a mean of $40/32=1.25$. Change the seed and see which statistic stays fixed.

[[simulation bacterial-lineage-tree]]

## Why does nature do it this way?

Noise seems like a problem, and cells do suppress it when precision matters (negative autoregulation, as you'll see in [feedback loops](./feedback-loops)). But noise can also be *useful*: a population with noisy gene expression hedges its bets, so some cells are already in the right state when the environment suddenly changes.

## Big Ideas

* A rate equation can predict a mean even when no individual path follows it closely.
* Relative noise and absolute noise can move in opposite directions.
* The same Fano factor can arise from different sources of variation.

## What Comes Next

[Transcriptional regulation](./transcriptional-regulation) introduces nonlinear rates. Once the rate depends nonlinearly on the count, substituting the mean count into it can give the wrong mean rate.

## Check Your Understanding

1. If both jump rates double at every count, which changes first, the direction probabilities or the waiting times?
2. Why would matched reporters scatter along the diagonal if all their fluctuations were shared?
3. Could a count with $F=1$ have a distribution other than Poisson? Try assigning probabilities to just 0 and 2.

## Challenge

For a tree of $g$ splits and $N$ molecules, find the probability that a particular leaf is empty. Use it to predict the expected number of empty leaves, then compare several seeds. Are the empty-leaf events independent? What would change if the total molecule count fluctuated from run to run?
