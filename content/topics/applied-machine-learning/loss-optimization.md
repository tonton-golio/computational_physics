# Loss Functions and Optimization

A loss assigns a cost to each prediction. Training adjusts the model parameters to reduce the average cost.

## Classification losses

**Zero-one loss** counts mistakes. Its flat regions give gradient descent no direction. **Hinge loss** penalizes predictions inside a margin, including correctly classified points too close to the boundary.

**Binary cross-entropy** assigns a cost of $-\log p$ when the model gives the observed class probability $p$. For binary labels:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left(y_i\log\hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\right)
$$

The negative sign makes a low probability for the observed class costly.

## Regression losses

For a residual $r$, **mean squared error** averages $r^2$ and **mean absolute error** averages $|r|$. A tenfold increase in the residual multiplies the squared penalty by 100 and the absolute penalty by ten.

**Huber loss** is quadratic near zero and linear beyond a chosen threshold. Its slope stays continuous, while a large residual has bounded influence on the derivative with respect to the prediction.

[[figure aml-loss-outlier-comparison]]

## Optimization dynamics

Gradient descent updates the parameters in the direction opposite to the loss gradient:

$$
\theta_{t+1}=\theta_t-\eta \nabla_{\theta}\mathcal{L}(\theta_t)
$$

The learning rate $\eta$ controls the step size. A very small value gives slow progress, while a large one can carry the iterate past a minimum and cause divergence.

Momentum accumulates a weighted history of gradients. RMSProp scales the step using recent squared gradients. Adam uses both first and second moments. Select an optimizer and step through its path on the same loss surface.

[[simulation aml-loss-landscape]]

## Validation and overfitting

Fit parameters on the training set and use a separate validation set to choose the model or stopping time. A falling training loss alongside a rising validation loss suggests overfitting. Reserve the test set for a final estimate after those choices.

With limited data, rotate the validation fold in cross-validation. For time series, train on earlier observations and validate on later ones to preserve the prediction task.

## Challenge

Your colleague insists on using a single 80/20 train-test split instead of k-fold cross-validation, arguing it is "good enough." Design an experiment using a small synthetic dataset that either vindicates or refutes their claim. Generate data with a known ground truth, compare the single-split estimate to the k-fold estimate, and measure how often each one is closer to the true error. Under what conditions does the single split fail most dramatically?
