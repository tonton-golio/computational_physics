# Optimization Methods

At an interior smooth minimum the gradient vanishes. Quasi-Newton methods infer curvature from gradient changes, much as [Broyden’s method](./nonlinear-systems) estimates a Jacobian.

## Key results

* Steepest descent can zigzag across narrow valleys.
* BFGS estimates curvature from gradient differences and can converge superlinearly near a regular minimizer.
* Conjugate gradients need $O(n)$ working storage apart from the operator, compared with $O(n^2)$ for a dense Hessian.
* Metaheuristics (simulated annealing, particle swarms, genetic algorithms) are frameworks for escaping local minima at the cost of convergence guarantees.

## Choosing an optimizer

Compare the cost of gradients, the number of variables and the curvature of the objective.

**Rules of thumb:**
* **Low dimensions, fast evaluations:** Grid search + Newton-Raphson. Works even for ugly landscapes.
* **Medium dimensions (~100):** BFGS if landscape is simple. BFGS + exploration if it's not.
* **High dimensions (up to millions):** Conjugate gradients. Slower convergence per step than BFGS, but you don't need to store a massive Hessian matrix.

Steepest descent zigzags in narrow valleys. Curvature information helps BFGS and conjugate gradients choose more efficient directions.

[[simulation rosenbrock-banana]]

## BFGS (Broyden-Fletcher-Goldfarb-Shanno)

Newton's method for optimization uses the Hessian $H$ to find the step: $H_k \Delta x_k = -\nabla f(x_k)$

*The Hessian tells you the curvature of the landscape, and Newton uses it to jump to the bottom of the local bowl. But computing the full Hessian is expensive.*

BFGS builds an approximation $B_k \approx H_k^{-1}$ using only gradient information:

$$B_{k+1} = \left(I - \frac{s_k y_k^T}{y_k^T s_k}\right) B_k \left(I - \frac{y_k s_k^T}{y_k^T s_k}\right) + \frac{s_k s_k^T}{y_k^T s_k}$$

where $s_k = x_{k+1} - x_k$ and $y_k = \nabla f(x_{k+1}) - \nabla f(x_k)$.

*Each step teaches you a bit more about the shape of the landscape.*

**The algorithm:**
1. **Start ignorant:** $B_0 = I$ (pretend the landscape is a simple bowl)
2. **Feel the slope:** $\Delta x_k = -B_k \nabla f(x_k)$
3. **Walk carefully:** Line search for step size (Wolfe conditions)
4. **Take the step:** $x_{k+1} = x_k + \alpha_k \Delta x_k$
5. **Learn from the step:** Update $B_{k+1}$
6. **Repeat** until $\|\nabla f\| < \text{tol}$

Under suitable smoothness and line-search conditions, BFGS converges superlinearly near a strict minimum. Storing the $n\times n$ approximation becomes expensive. **L-BFGS** retains only the last $m$ step pairs, reducing storage from $O(n^2)$ to $O(mn)$.

## Conjugate Gradient Method

For high-dimensional problems, even $O(n^2)$ storage is too much. CG uses only $O(n)$.

For a positive-definite quadratic, conjugate directions satisfy $d_i^T H d_j = 0$ for distinct indices. In exact arithmetic, a line minimization preserves progress along earlier directions.

**Nonlinear CG (Fletcher-Reeves):**
1. $d_0 = -\nabla f(x_0)$
2. Line search for $\alpha_k$
3. $x_{k+1} = x_k + \alpha_k d_k$
4. $\beta_{k+1} = \frac{g_{k+1}^T g_{k+1}}{g_k^T g_k}$
5. $d_{k+1} = -g_{k+1} + \beta_{k+1} d_k$

The direction update costs $O(n)$ for nonlinear CG and $O(n^2)$ for dense BFGS. Both also pay for gradient evaluations and line searches.

## Simulated Annealing

*Think of shaking a box of balls on a bumpy surface. At high temperature (lots of shaking), balls jump out of shallow dips and explore widely. As you cool (less shaking), they settle into the deepest valleys.*

1. Perturb $x$ by random $\Delta x$
2. Compute $\Delta E = f(x+\Delta x) - f(x)$
3. Accept with probability $P = e^{-\Delta E/k_BT}$
4. Cool: $T_{k+1} = \alpha T_k$

*The trick: sometimes accept a worse solution. This lets you escape local minima early on, then settle into the global minimum as temperature drops.*

## Particle Swarm Optimization

Maintain a swarm of particles $x_1, \dots, x_m \in \mathbb{R}^n$. Each step:
1. Pick a "free will" direction $\delta$ for each particle
2. Compute pairwise energy differences
3. Follow particles with better solutions
4. Update: $\Delta x_i = \sum_j \alpha_{ij}\phi_{ij}d_{ij} + \iota\delta_i$

Vectorize the calculation across samples.

```python
fs = array([f(x) for x in xs])
F = fs[:, np.newaxis] - fs[np.newaxis, :]   # all pairwise energy differences at once
Phi = (1 - np.sign(F)) / 2                  # who's better than whom?
X += np.sum(alpha[:,:,np.newaxis] * phi[:,:,np.newaxis] * d, axis=1)  # swarm update
```

## Genetic Algorithms

Four ingredients for evolution:
1. **Representation:** A genetic code
2. **Mating:** Splitting and recombining genomes
3. **Selection Pressure:** Who survives to the next generation?
4. **Mutation:** Random perturbations to explore new territory

> **Challenge.** Implement simulated annealing in 20 lines of Python. Minimize the Rastrigin function $f(x) = 10n + \sum(x_i^2 - 10\cos(2\pi x_i))$ in 2D. Start at $T=100$, cool with $\alpha=0.999$. Plot the path — watch it jump around at first, then settle down.

---

## Questions

1. Why does steepest descent zigzag in an elongated valley, and how does BFGS fix this?
2. Simulated annealing sometimes accepts worse solutions. Why is this a feature, not a bug?
3. Conjugate gradient directions satisfy $d_i^T H d_j = 0$. Why does this prevent backtracking?

## Challenge

Minimize the 2D Rosenbrock function $f(x, y) = (1-x)^2 + 100(y - x^2)^2$ using (a) gradient descent with fixed learning rate, (b) BFGS via `scipy.optimize.minimize`, and (c) hand-rolled simulated annealing. Plot trajectories on a contour plot. Record function evaluations and final error for each.
