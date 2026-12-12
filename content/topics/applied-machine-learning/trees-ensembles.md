# Decision Trees and Ensemble Methods

A decision tree splits observations by feature value to make the resulting groups more homogeneous.

## Decision trees

A decision tree recursively partitions feature space by choosing, at each node, the question (feature and threshold) that produces the purest child groups. But how do we measure "pure"?

Gini asks "how mixed is this crowd?" Entropy asks "how surprised am I by the next person I meet?" Both work; Gini is faster, so it is the default in most libraries.

$$
G(S)=1-\sum_{k=1}^{K}p_k^2 \qquad H(S)=-\sum_{k=1}^{K}p_k\log p_k
$$

When every sample in a group belongs to the same class, both scores hit zero -- perfectly pure. When classes are evenly mixed, both peak. In practice, they give very similar trees.

Trees are wonderfully interpretable -- you can draw them on a whiteboard and explain every prediction. But a single deep tree will memorize the training data, fitting noise along with signal. That is where ensembles come in.

[[figure aml-tree-growth-steps]]

## Ensemble methods

The key insight: combining many imperfect models can produce something much better than any individual.

**Random forests** average trees trained on bootstrap samples, considering a random subset of features at each split. Less correlation between trees reduces the variance of their average.

**Gradient boosting** adds trees sequentially. Each new tree approximates the negative gradient of the loss with respect to the current predictions. For squared error this amounts to fitting residuals.

## Bias-variance intuition

A very shallow tree (depth 2) is like a tourist with one simple rule: "If you are north of the river, go east." Too simple to capture the real layout -- that is **high bias**, underfitting. A very deep tree that memorizes every turn you have ever taken works perfectly on streets you have seen but fails on new ones -- **high variance**, overfitting.

Bagging fights variance by averaging many high-variance trees. Each tree overfits differently, and the errors cancel. Boosting fights bias by building a sequence of simple trees that progressively correct each other's mistakes. In practice, gradient boosting with careful tuning (early stopping, regularization) is one of the most powerful methods for structured data.

[[simulation aml-tree-split-impurity]]

## So what did we really learn?

A decision tree is the most interpretable nonlinear model that exists -- you can literally read it out loud and explain every prediction. That interpretability is also its weakness: a single tree deep enough to be accurate will memorize the training data.

Bagging and boosting are two philosophies for turning weak models into strong ones. Bagging parallelizes imperfect estimators and averages away their independent errors. Boosting serializes them and forces each new one to focus on what the others got wrong.

On tabular data, compare boosted trees against neural networks using the same validation split.

## Challenge

Construct a minimal synthetic dataset in two dimensions where a single decision tree with unlimited depth achieves near-perfect training accuracy but poor test accuracy, while a random forest achieves both. Then flip the experiment: find a dataset where boosting outperforms the random forest. What property of the data determines which ensemble approach wins?
