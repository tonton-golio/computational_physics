# Analysis and Theory of Deep Learning

Two models fit every noisy measurement you took. One predicts the next measurement accurately. The other gives wildly different answers if you nudge the input. What did zero training error leave out?

## Double descent

In **double descent**, test error falls, peaks near the point where a model first fits every training example, then falls again as capacity grows.

The peak can also appear when varying training time or sample size. Its size depends on noise, regularization and the optimizer.

Imagine fitting $Xw=y$ to noisy readings. A small singular value $\sigma$ of $X$ means that changing the weights along one direction barely changes the predictions. To fit a noise component of size $\epsilon$ in the corresponding output direction, you need a weight change of size $\epsilon/\sigma$. That can make a new prediction extremely sensitive to the noise. With more parameters, there can be many exact fits, and the optimizer's choice among them matters.

In the illustrative curves, double **Number of samples** from 100 to 200. Track where training error reaches zero and where test error peaks. Here the demo sets that threshold at one parameter per sample. A real network can reach it at a different size.

[[simulation adl-double-descent]]

## The neural tangent kernel

Under suitable scaling at infinite width, gradient descent approaches kernel dynamics with a fixed **neural tangent kernel**.

$$
\Theta(\mathbf{x}, \mathbf{x}') = \left\langle \nabla_\theta f(\mathbf{x}; \theta_0), \, \nabla_\theta f(\mathbf{x}'; \theta_0) \right\rangle.
$$

Why a dot product? Take one gradient step on the loss $\tfrac12(f(x)-y)^2$ of a single training point. It changes the parameters by $-\eta(f(x)-y)\nabla_\theta f(x)$. To first order, the change in the prediction at a second point $x'$ is

$$
\Delta f(x')\approx-\eta(f(x)-y)\Theta(x',x).
$$

Parallel gradients let an update at one point carry over to the other. Orthogonal gradients give no first-order change there. If the kernel stays fixed, repeated updates under squared loss lead to linear dynamics for the prediction errors.

Finite networks can also change the features they represent during training.

## Loss landscapes

At a stationary point the slope vanishes. The **Hessian**, the matrix of second derivatives, measures curvature. A small step of size $s$ along a unit eigenvector with eigenvalue $\lambda$ changes the loss by about $\lambda s^2/2$. Mixed signs imply a saddle. All positive eigenvalues guarantee a strict local minimum. Zero eigenvalues can require a closer look.

Increase **Minima sharpness** and compare the width of the basins. Where would the same small step cost the most loss?

[[simulation adl-loss-landscape]]

A two-dimensional slice can hide downhill directions. Even a sharp minimum in this plot may be a saddle in the full parameter space.

## Adversarial robustness

Small input perturbations can change a classifier’s prediction even when the change is hard to see.

Suppose you can change each pixel by at most $\epsilon$. For a small perturbation $\delta$, the first-order change in loss is $\sum_i(\partial L/\partial x_i)\delta_i$. You maximize each term by choosing the sign of its derivative and using the full allowance. That gives the **fast gradient sign method** (FGSM), before clipping to the valid pixel range.

$$
x_{\text{adv}} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(x, y; \theta)).
$$

Set **Perturbation** to zero and increase it one tick at a time. Which pair of score curves crosses when the predicted class changes? These scores are illustrative. In an experiment, you would compute both the gradient and the predictions from the trained model.

[[simulation adl-adversarial-attack]]

**Adversarial training** aims to minimize the loss under the worst allowed input perturbation.

$$
\min_\theta \mathbb{E}_{(x,y)} \left[\max_{\|\delta\| \leq \epsilon} \mathcal{L}(x + \delta, y; \theta)\right].
$$

Measure accuracy on both clean and perturbed inputs. Improving robustness can lower clean accuracy.

```python
# FGSM attack
def fgsm_attack(model, x, y, epsilon=0.03):
    x = x.detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    x_adv = x + epsilon * grad.sign()
    return x_adv.detach().clamp(0, 1)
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

## Big Ideas

* Interpolation alone does not determine generalization.
* Hessian eigenvalues reveal local curvature.
* Robustness depends on how quickly the output changes under input perturbations.

## What Comes Next

Go back to a model you have trained. Choose a perturbation your measuring instrument might introduce and track the prediction as you increase it. Compare that sensitivity with the held-out error. A model that passes one test may still fail the other.
