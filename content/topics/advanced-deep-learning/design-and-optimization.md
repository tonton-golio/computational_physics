# Design and Optimization of Deep Learning

Imagine fitting a curve to thousands of noisy measurements. Two runs start from exactly the same weights. One barely moves and the other jumps across the valley. Before changing the model, how could you tell whether the step size or the gradient estimate caused the difference?

## Stochastic gradient descent

**Stochastic gradient descent** (SGD) updates parameters using a mini-batch gradient estimate:

$$
\theta_{t+1} = \theta_t - \eta \, \hat{g}_t, \qquad \hat{g}_t = \frac{1}{|B|} \sum_{i \in B} \nabla_\theta \mathcal{L}_i(\theta_t).
$$

Pick a batch uniformly at random. Its mean gradient estimates the gradient of the full dataset. If the examples are independent and each contributes variance $\sigma^2$ to one component, the variance of their average is $\sigma^2/|B|$. Four times as many examples halve the typical fluctuation. Correlated frames from one experiment give less of a reduction.

**SGD with momentum** adds a velocity term. Think of a heavy ball rolling downhill: it picks up speed in the consistent downhill direction and resists being deflected by small bumps:

$$
v_{t+1} = \mu v_t + \hat{g}_t, \qquad \theta_{t+1} = \theta_t - \eta v_{t+1}.
$$

Typical $\mu = 0.9$.

## Adaptive learning rate methods

When one parameter changes the loss much faster than another, a single step size can be awkward. **RMSProp** divides each gradient component by a running estimate of its root mean square, with a small constant to avoid division by zero. **Adam** also smooths the gradient in the numerator. **AdamW** applies weight decay separately from this rescaling.

Compare the paths on the same quadratic surface below. Set **Momentum** to zero. The two SGD paths should coincide because the previous velocity drops out of the update. Raise momentum to 0.9 and look for turns after the path crosses the minimum. The demo uses exact gradients so you can isolate the update rule from sampling noise.

[[simulation adl-optimizer-trajectories]]

## Which optimizer to choose

Try SGD with momentum and AdamW on the same training and validation split. Tune the learning rate separately for each. Compare validation loss after equal compute budgets, then repeat with fresh initial weights. A small advantage on a single run may vanish across seeds.

```python
# AdamW with weight decay
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# SGD with momentum for vision
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
```
<!--code-toggle-->
```pseudocode
// AdamW with weight decay
optimizer = ADAMW(model.parameters(), lr=3e-4, weight_decay=0.01)

// SGD with momentum for vision
optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
```

## Initialization

Before training begins, the weights must start somewhere. This seemingly mundane choice can make or break training. If weights are too large, activations explode and gradients blow up. If too small, activations shrink to zero and gradients vanish. The goal is to keep the variance of activations and gradients approximately constant across layers.

* **Xavier/Glorot**: $W \sim \mathcal{N}(0, 2/(n_{\text{in}} + n_{\text{out}}))$. Designed for linear or sigmoid activations.
* **He/Kaiming**: $W \sim \mathcal{N}(0, 2/n_{\text{in}})$. Designed for ReLU, which kills half the signal (negative values become zero), so the variance needs doubling to compensate.

```python
# He initialization for ReLU networks
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')

# Xavier initialization for sigmoid/tanh
nn.init.xavier_normal_(layer.weight)
```
<!--code-toggle-->
```pseudocode
// He initialization for ReLU networks
KAIMING_INIT(layer.weight, mode="fan_in", activation="relu")

// Xavier initialization for sigmoid/tanh
XAVIER_INIT(layer.weight)
```

## Residual connections

Deep networks suffer from a counterintuitive **degradation problem**: adding more layers can actually *increase* training error, even though the network has strictly more capacity. A deeper network should do at least as well as a shallower one -- the extra layers could just learn the identity function. But in practice, learning the identity is surprisingly hard.

**Residual connections** solve this elegantly. Instead of asking the network to learn the full transformation, you ask it to learn only the *difference* from the identity:

$$
\mathbf{h}_{l+1} = \mathbf{h}_l + F(\mathbf{h}_l; \theta_l).
$$

It's like telling the network: "If you can't figure out what to do, at least copy what was already there." If the optimal transformation is close to identity, the network only needs to learn a small residual $F \approx 0$, which is far easier than learning the full mapping from scratch.

Differentiate that update. Its Jacobian is $I+J_F$, so even when the derivatives of $F$ are small, the identity term passes a signal backward. This can help preserve gradients through many blocks. The two terms can also cancel, so the shortcut alone is no guarantee.

Compare depths of 8 and 40 at the same learning rate. In the illustrated model the gradient scale without shortcuts contains a factor $0.85^L$ for depth $L$. Predict which curve will change more before moving the slider. These synthetic curves isolate a possible failure mechanism.

[[simulation adl-skip-connection-ablation]]

## Learning rate schedules

The learning rate is arguably the single most important hyperparameter. Too high and training diverges. Too low and it crawls. The best strategy is to change it during training:

* **Cosine annealing**: $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t / T))$. Smooth decay that naturally reaches a minimum at the end of training.
* **Warmup**: Linearly increase $\eta$ from zero over the first few thousand steps. Without warmup, the initial random gradients can push parameters far from their initialization before the model has learned anything useful. Essential for large batches and transformers.
* **One-cycle policy**: Warmup then cosine decay; often yields faster convergence.

Enable **Warmup + Cosine** and **One-Cycle**. With 100 epochs and a warmup fraction of 0.10, the first schedule peaks after ten epochs. Set the fraction to 0.30. The two curves now coincide because the demo uses the same cosine decay and places the one-cycle peak 30% of the way through.

[[simulation adl-lr-schedule-comparison]]

A **learning rate range test** sweeps the rate upward during a short run. Compare batch sizes of 8 and 128 below. Look at the scatter around the smoothed loss and find the range where the loss begins to fall. The suggested rate is a candidate. Restore your starting weights and compare several nearby rates on validation data.

[[simulation adl-lr-finder]]

```python
# Cosine annealing
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# One-cycle policy
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, total_steps=1000)
```
<!--code-toggle-->
```pseudocode
// Cosine annealing
scheduler = COSINE_ANNEALING(optimizer, T_max=100, eta_min=1e-6)

// One-cycle policy
scheduler = ONE_CYCLE(optimizer, max_lr=0.01, total_steps=1000)
```

## Regularization techniques

Deep networks have enormous capacity to memorize training data. Regularization forces them to find simpler patterns that generalize.

**Inverted dropout** sets each activation to zero with probability $p$ during training and scales surviving activations by $1/(1-p)$ to preserve their expectation. At inference the layer acts as the identity.

**Batch normalization** normalizes activations within each mini-batch:

$$
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta.
$$

Benefits: smoother loss landscapes, faster training, reduced sensitivity to initialization. **Layer normalization** does the same across features instead of across the batch, making it the right choice for transformers and variable-length sequences.

**Data augmentation** enlarges the effective training set through transformations -- rotations, crops, color jitter. It forces the network to learn that a cat rotated 15 degrees is still a cat.

**Weight decay** shrinks parameters toward zero. With plain gradient descent, adding $\lambda\|\theta\|^2/2$ to the loss contributes $-\eta\lambda\theta$ to each update. AdamW applies that shrinkage directly so its adaptive gradient scaling leaves the decay term alone.

Keep **Weight decay** at zero and increase **Dropout rate** from 0 to 0.5. Compare the final training and validation losses with the baseline. A smaller gap can come from making the training fit worse. Which curve tells you whether predictions on unseen examples actually improved?

[[simulation adl-regularization-effects]]

## The hyperparameter search

You've built a network, picked an optimizer, added regularization. Now the hardest question: what learning rate? How much dropout? How many layers?

**Grid search** tries every combination on a grid. It was hopeless -- add a few hyperparameters and the grid explodes exponentially.

**Random search** sounds worse but is actually much better, because not all hyperparameters are equally important. If the learning rate matters far more than dropout, random search explores more distinct learning rates in the same budget.

**Bayesian optimization** got even cleverer: it builds a surrogate model of the validation loss as a function of hyperparameters, then picks the next configuration to try by maximizing expected improvement. Each experiment teaches the model something about the landscape.

## Big Ideas

* Batch size changes the noise in the gradient estimate. The optimizer controls how that estimate moves the weights.
* An identity shortcut gives gradients a direct path through a block.
* A small training–validation gap can occur when both losses are high.

## What Comes Next

A dense layer learns a separate weight for every input and output pair. [Convolutional Neural Networks](./cnn) asks how many weights you can reuse when the same pattern appears in many places.
