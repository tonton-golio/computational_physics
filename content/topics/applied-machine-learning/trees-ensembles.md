# Decision Trees and Ensemble Methods

Two detectors measure the same incoming particle. You have a cloud of labeled events and a pair of readings for each event. If you could ask just one yes-or-no question about a reading, which question would separate the particle types best?

## Decision trees

A **decision tree** chooses a feature and a threshold, then repeats the process on each side of the split. To compare possible cuts, first measure how mixed a group $S$ is. If $p_k$ is the fraction in class $k$, the **Gini impurity** is the chance that two labels drawn independently with replacement disagree. **Entropy** measures the average surprise in bits.

$$
G(S)=1-\sum_k p_k^2,\qquad
H(S)=-\sum_k p_k\log_2 p_k.
$$

Draw two labels from an even mixture of two classes. Whatever the first label, the second has a 50% chance of disagreeing. That gives $G=0.5$. A pure group has $G=0$.

What if a split peels off a single pure point and leaves everyone else mixed? Weight each child's impurity by its share of the data. A split with 10 pure events and 90 evenly mixed events scores $0.1(0)+0.9(0.5)=0.45$.

For each feature below, slide the threshold to minimize **Weighted Gini**. Try a cut near the edge as well. Can you get one child completely pure while barely improving the weighted score?

[[simulation aml-tree-split-impurity]]

Now let the tree grow. Use **Next Split** and track **Avg Gini** as each region breaks into two. A later split can use a different feature or threshold in each region.

[[simulation aml-tree-growth-steps]]

A small tree lets you trace a prediction by hand. A deep tree can also isolate a noisy reading in a leaf of its own. How stable would those cuts be on a fresh set of measurements?

## Ensemble methods

The key insight: combining many imperfect models can produce something much better than any individual.

**Random forests** average trees trained on bootstrap samples, considering a random subset of features at each split. Less correlation between trees reduces the variance of their average.

**Gradient boosting** adds trees sequentially. Each new tree approximates the negative gradient of the loss with respect to the current predictions. For squared error this amounts to fitting residuals.

## Bias and variance

Suppose you repeatedly measure a noisy oscillation. If a shallow tree consistently misses a peak, its average prediction is wrong there. That's **bias**. If a deeper tree predicts a different height for every fresh dataset, you're seeing **variance**.

In the plot, fix the noise level and press **New Data** a few times. Compare the prediction near the same peak with one tree and with 50. Both fits see noisy samples of the same sine wave.

[[simulation aml-forest-vs-single-tree]]

Why doesn't averaging always solve the problem? Imagine $M$ trees with prediction variance $\sigma^2$ and the same pairwise correlation $\rho$. The variance of their mean contains $M$ individual variances and $M(M-1)$ covariance terms, all divided by $M^2$. That gives

$$
\mathrm{Var}(\bar f)=\sigma^2\left(\rho+\frac{1-\rho}{M}\right).
$$

*Independent errors average away. Shared errors remain even in a very large forest.*

## When two readings matter together

For an **exclusive or** (XOR) rule, an event qualifies if exactly one detector fires. On four equally common binary inputs, splitting on either detector alone leaves two equally mixed groups. Yet splitting again on the other detector separates them perfectly. A greedy tree that requires an immediate impurity decrease could miss the solution.

Choose **Single Tree**, set the maximum depth to 1, then increase it. These readings have noise even at the default setting. Try **Add noise** and compare the ensemble methods. The readout measures training accuracy. What extra data would you need before choosing a model?

[[simulation aml-tree-ensemble-xor]]

## So what did we really learn?

* A split earns its place by improving the weighted score across both children.
* The benefit of averaging depends on how strongly the trees' errors move together.
* Two features that look useless separately can be decisive together.

## What Comes Next

A detector may have hundreds of channels measuring variations of the same signal. [Dimensionality Reduction](./dimensionality-reduction) asks how many independent directions you really need.

## Check Your Understanding

1. What happens to the variance of a forest if every tree makes exactly the same prediction?
2. Could the first split in a useful tree leave the Gini score unchanged?

## Challenge

Construct a minimal synthetic dataset in two dimensions where a single decision tree with unlimited depth achieves near-perfect training accuracy but poor test accuracy, while a random forest achieves both. Then flip the experiment: find a dataset where boosting outperforms the random forest. What property of the data determines which ensemble approach wins?
