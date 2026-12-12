# Loss Functions and Optimization

Suppose a detector flags a pulse as noise. Should the model pay the same penalty if it was barely leaning toward noise as if it was 99.99% sure? Your choice of **loss function** decides how hard each mistake pushes back during training.

## Classification losses

**Zero-one loss** counts mistakes. Its flat regions give gradient descent no direction. **Hinge loss** penalizes predictions inside a margin, including correctly classified points too close to the boundary.

**Binary cross-entropy** assigns a cost of $-\log p$ when the model gives the observed class probability $p$. For binary labels:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left(y_i\log\hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\right)
$$

For a real pulse, assigning probability $0.1$ costs about $2.30$ in natural log units. Assigning $0.01$ costs about $4.61$. Every tenfold drop adds the same penalty, $\log 10$.

Read the horizontal axis as a score $s$ for a positive example. At $s=0.5$ the classifier is correct, so zero-one loss is zero. Hinge loss is $\max(0,m-s)$. Move the margin $m$ from 1 to 0.5 and watch where that curve reaches zero. The squared curve uses the same axis for a regression residual.

[[simulation aml-loss-functions]]

## Regression losses

For a residual $r$, **mean squared error** averages $r^2$ and **mean absolute error** averages $|r|$. A tenfold increase in the residual multiplies the squared penalty by 100 and the absolute penalty by ten.

**Huber loss** is quadratic near zero and linear beyond a chosen threshold. Its slope stays continuous, while a large residual has bounded influence on the derivative with respect to the prediction.

Suppose you fit a line $\hat y=a+bx$ to a spring calibration. With $r=y-\hat y$, the chain rule gives the slope gradient for one reading before averaging

$$
\frac{\partial r^2}{\partial b}=-2xr.
$$

*Double the error at the same load and you double the push on the slope.* For absolute loss the derivative is $-x\,\mathrm{sign}(r)$ away from zero. A large load $x$ can still give a point considerable leverage under either loss.

[[figure aml-loss-outlier-comparison]]

Set **Outlier count** to 1 and **Huber delta** to 1. Increase the outlier strength from 5 to 15. Compare the lines near the right edge, then increase the threshold to 5. Which fit keeps responding to a larger error after the Huber slope has leveled off? The lines show a fixed number of optimization steps, so small gaps can also reflect incomplete convergence.

[[simulation aml-loss-curves-outliers]]

## Optimization dynamics

Gradient descent subtracts a multiple of the loss gradient at each step

$$
\theta_{t+1}=\theta_t-\eta \nabla_{\theta}\mathcal{L}(\theta_t)
$$

The learning rate $\eta$ controls the step size. A very small value gives slow progress, while a large one can carry the iterate past a minimum and cause divergence.

Momentum accumulates a weighted history of gradients. RMSProp scales the step using recent squared gradients. Adam uses both first and second moments. On the simple bowl $L(w)=kw^2/2$ with $k>0$, one step gives $w_{t+1}=(1-\eta k)w_t$. You get closer to zero when $|1-\eta k|<1$. Crossing the minimum can still be fine. The danger comes when the overshoot grows.

Enable **Show loss curve** and select **Getting Stuck Demo**. Run 200 steps, then repeat from that preset after raising the learning rate to 0.05. How much progress does each run make on the same surface?

[[simulation aml-loss-landscape]]

## Validation and overfitting

Fit parameters on the training set and use a separate validation set to choose the model or stopping time. A falling training loss alongside a rising validation loss suggests overfitting. Reserve the test set for a final estimate after those choices.

With limited data, rotate the validation fold in cross-validation. For time series, train on earlier observations and validate on later ones to preserve the prediction task.

In the illustrative curves, start with 50 epochs and compare training shares of 60% and 40%. Pick a stopping point using only the validation curve. Why would choosing the epoch with the lowest test loss give an optimistic estimate?

[[simulation aml-validation-split]]

## So what did we really learn?

* The derivative of the loss tells you which errors drive a parameter update.
* The same learning rate can be slow on a shallow slope and unstable in a steep direction.

## What Comes Next

A straight line treats every observation with the same rule. [Decision Trees and Ensemble Methods](./trees-ensembles) asks when splitting the data into regions helps.

## Check Your Understanding

1. Could a zero-one loss of zero coexist with a positive hinge loss on every point?
2. If two sensors measure the same experimental run, what might leak across a random split of their readings?

## Challenge

Your colleague insists on using a single 80/20 train-test split instead of k-fold cross-validation, arguing it is "good enough." Design an experiment using a small synthetic dataset that either vindicates or refutes their claim. Generate data with a known ground truth, compare the single-split estimate to the k-fold estimate, and measure how often each one is closer to the true error. Under what conditions does the single split fail most dramatically?
