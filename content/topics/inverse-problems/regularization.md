# Regularization

Suppose a scale reads 10 kg with two sealed boxes on it. Are the boxes 5 kg each, or 9 kg and 1 kg? A more precise scale still measures just the sum. **Regularization** lets you choose among plausible answers by stating a preference explicitly.

## The Setup

We start with a linear forward problem plus noise:

$$
\mathbf{d} = \mathbf{Gm} + \boldsymbol{\eta},
$$

where $\boldsymbol{\eta}$ is measurement noise. We want to recover $\mathbf{m}$ from $\mathbf{d}$.

For the boxes, $\mathbf G=(1,1)$. Moving a kilogram from one box to the other changes the model by $(1,-1)^T$ and leaves the reading unchanged. All changes that leave the data fixed form the **null space**.

A second scale with a slightly different sensitivity to the two boxes might barely register that transfer. Dividing a noisy reading by a tiny sensitivity amplifies the noise. Small **singular values** describe exactly these weakly measured directions.

---

## The L-Curve: Two Forces Fighting

Solve the problem several times, increasing the penalty strength $\epsilon$ each time. Plot the residual norm $\|\mathbf d-\mathbf G\mathbf m\|$ against the model norm $\|\mathbf m\|$ on logarithmic axes. Moving along the curve tells you how much extra model amplitude you need to buy a smaller residual.

A pronounced bend suggests a compromise. Some curves have several bends or none, so check the residual against the known uncertainty before trusting the choice.

---

## The Tikhonov Objective

For a penalty on amplitude, minimize

$$
J(\mathbf{m}) = \|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2.
$$

Among exact fits to the box reading, write the masses as $5+t$ and $5-t$. Their squared norm is $50+2t^2$, smallest when the split is even. For $\epsilon>0$ the total can also shrink. Setting the derivative of $(10-2m)^2+2\epsilon^2m^2$ to zero gives $m=10/(2+\epsilon^2)$ per box. The equal split came entirely from the penalty.

In general, set the gradient to zero and solve the resulting linear system. Its solution is

$$
\hat{\mathbf{m}} = (\mathbf{G}^T\mathbf{G} + \epsilon^2\mathbf{I})^{-1}\mathbf{G}^T\mathbf{d}.
$$

Along a direction with sensitivity $s$, the same calculation reduces to minimizing $(d-sm)^2+\epsilon^2m^2$. The estimate is $sd/(s^2+\epsilon^2)$. When $s$ is large compared with $\epsilon$, this is close to $d/s$. When $s$ is tiny, the estimate shrinks toward zero.

---

## Choosing $\epsilon$ in Practice

The **discrepancy principle** asks for a residual comparable to the measurement noise. With $N$ independent errors of mean zero and standard deviation $\sigma$, the expected squared noise norm is $N\sigma^2$. That gives a rough target of $\sqrt N\,\sigma$ for the residual norm.

The experiment uses 30 measurements. Leave Parameters at 20 and increase Noise level from 0.05 to 0.20. Your target moves from about 0.27 to 1.10. Compare the marked corner with that prediction. Which recovered curve follows the dashed true model most closely?

[[simulation l-curve-construction]]

The next sweep reconstructs density contrasts from gravity data. Follow a row of the heatmap across depth, then compare rows for increasing $\epsilon$. A smaller model norm penalizes amplitude. To penalize rapid changes between neighbors directly, replace $\|\mathbf m\|^2$ with $\sum_j(m_{j+1}-m_j)^2$.

[[simulation tikhonov-regularization]]

## Big Ideas

* A unique regularized answer can still depend on assumptions about invisible directions.
* A small residual can come from fitting noise. Synthetic data give you a way to check.

## What Comes Next

[Bayesian inversion](./bayesian-inversion) connects the penalty to a prior and measures how much uncertainty remains after observing the data.

## Let's Make Sure You Really Got It

1. For the two boxes, what extra measurement would reveal the mass difference?
2. If you sweep $\epsilon$ from very small to very large and plot the L-curve, describe qualitatively what you expect to see in the model $\hat{\mathbf{m}}$ at each extreme. What feature of the plot suggests a compromise?
3. Why does adding $\epsilon^2\mathbf{I}$ to $\mathbf{G}^T\mathbf{G}$ stabilize the inversion? What does this operation do to the eigenvalues of the matrix?

## Challenge

Design a controlled numerical experiment to compare two regularization parameter selection methods — the L-curve corner and the discrepancy principle — on the same ill-conditioned system. Generate synthetic data with known noise level $\sigma$, apply both methods across a range of noise realizations, and measure how often each method lands within a factor of 2 of the "oracle" $\epsilon$ (the one that minimizes true model error, which you can compute because you know the truth). Under what noise conditions does the discrepancy principle outperform the L-curve, and why?
