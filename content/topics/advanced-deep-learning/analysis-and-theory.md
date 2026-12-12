# Analysis and Theory of Deep Learning

## The puzzle of generalization

A network can interpolate its training data and still predict unseen examples accurately. Which properties of the model and optimizer make that possible?

## Double descent

In **double descent**, test error falls, peaks near the point where a model first fits every training example, then falls again as capacity grows.

The peak can also appear when varying training time or sample size. Its size depends on noise, regularization and the optimizer.

[[simulation adl-double-descent]]

## The neural tangent kernel

Under suitable scaling at infinite width, gradient descent approaches kernel dynamics with a fixed **neural tangent kernel**.

$$
\Theta(\mathbf{x}, \mathbf{x}') = \left\langle \nabla_\theta f(\mathbf{x}; \theta_0), \, \nabla_\theta f(\mathbf{x}'; \theta_0) \right\rangle.
$$

With squared loss, the predictions then follow linear dynamics governed by the kernel at initialization.

Finite networks can also change the features they represent during training.

## Loss landscapes

At a stationary point, mixed Hessian signs imply a saddle. A positive definite Hessian guarantees a strict local minimum. Zero eigenvalues can require higher-order analysis.

[[simulation adl-loss-landscape]]

A two-dimensional slice can hide downhill directions. Even a sharp minimum in this plot may be a saddle in the full parameter space.

## Adversarial robustness

Small input perturbations can change a classifier’s prediction even when the change is hard to see.

The simplest attack is **FGSM**, which perturbs the input in the direction that increases the loss most rapidly:

$$
x_{\text{adv}} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(x, y; \theta)).
$$

Iterative methods refine the perturbation over several steps.

**Adversarial training** fights back by including worst-case perturbations in the training set:

$$
\min_\theta \mathbb{E}_{(x,y)} \left[\max_{\|\delta\| \leq \epsilon} \mathcal{L}(x + \delta, y; \theta)\right].
$$

Measure accuracy on both clean and perturbed inputs. Improving robustness can lower clean accuracy.

```python
# FGSM attack
def fgsm_attack(model, x, y, epsilon=0.03):
    x.requires_grad = True
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    x_adv = x + epsilon * x.grad.sign()
    return x_adv.clamp(0, 1)
```
<!--code-toggle-->
```pseudocode
FUNCTION fgsm_attack(model, x, y, epsilon=0.03):
    ENABLE_GRADIENTS(x)
    loss = CROSS_ENTROPY(model(x), y)
    BACKWARD(loss)
    x_adv = x + epsilon * SIGN(GRADIENT(x))
    RETURN CLAMP(x_adv, 0, 1)
```

## Uncertainty quantification

Neural networks are often dangerously overconfident. A classifier might assign 99.9% probability to the wrong class. Methods for calibrating uncertainty:

* **MC Dropout**: Multiple forward passes with dropout enabled at test time; variance across predictions estimates uncertainty.
* **Deep ensembles**: Train multiple models with different initializations; disagreement indicates uncertainty. Simple and effective, but expensive.
* **Temperature scaling**: Post-hoc calibration by dividing logits by a learned temperature $T$.

## Interpretability

Understanding what networks learn -- and why they make specific decisions -- is critical for deploying them responsibly:

* **Gradient-based methods** (saliency maps, Grad-CAM): Highlight input regions that most affect the output.
* **Feature visualization**: Optimize an input to maximally activate a specific neuron, revealing the patterns it responds to.
* **Mechanistic interpretability**: Reverse-engineer the learned circuits inside trained networks. Transformer language models develop **induction heads** -- attention patterns that copy previously seen sequences -- which compose in specific ways to implement in-context learning. Networks learn interpretable, reusable subroutines.

## Key results

* Interpolation alone does not determine generalization.
* Hessian eigenvalues reveal local curvature.
* Robustness depends on how quickly the output changes under input perturbations.
