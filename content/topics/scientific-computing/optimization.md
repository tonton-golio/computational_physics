# Optimization Methods

At an interior smooth minimum the gradient vanishes. Quasi-Newton methods infer curvature from gradient changes, much as [Broyden’s method](./nonlinear-systems) estimates a Jacobian.

## Key results

* Steepest descent can zigzag across narrow valleys.
* BFGS estimates curvature from gradient differences and can converge superlinearly near a regular minimizer.
* Conjugate gradients need $O(n)$ working storage apart from the operator, compared with $O(n^2)$ for a dense Hessian.
* Metaheuristics (simulated annealing, particle swarms, genetic algorithms) are frameworks for escaping local minima at the cost of convergence guarantees.

## Choosing an optimizer

Compare the cost of gradients, the number of variables and the curvature of the objective.

On a small grid you can try many starting points. For a smooth objective with many unknowns, it may be cheaper to keep a few recent gradients than to store every second derivative.

Look at the Rosenbrock function $f(x,y)=(1-x)^2+100(y-x^2)^2$. Both squares vanish at $(1,1)$. Moving away from the parabola $y=x^2$ is expensive, but once you're close to it, progress along the valley can be slow.

Select **Both** and start at $(-1,1.5)$. Compare the final values after 10 steps and after 100. Halve the GD learning rate. Which path changes? The Newton method uses curvature to propose a direction and shortens the step until the loss falls. When that direction points uphill, the simulation falls back to the negative gradient.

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
3. For a symmetric proposal, accept with probability $P=\min(1,e^{-\Delta E/(k_BT)})$
4. Cool: $T_{k+1} = \alpha T_k$

*Downhill moves always pass. The colder the system, the less likely it is to accept a fixed uphill cost.* Cooling too quickly can leave the search in a local minimum.

## Particle Swarm Optimization

Each particle keeps its position $x_i$, its velocity $v_i$ and the best position $p_i$ it has visited. The entire swarm shares the best position $g$ found so far. A typical update combines momentum with two random pulls.

$$
\begin{aligned}
v_i &\gets wv_i+c_1r_1(p_i-x_i)+c_2r_2(g-x_i),\\
x_i &\gets x_i+v_i.
\end{aligned}
$$

Here $w$ controls momentum, $c_1$ and $c_2$ set the strength of the pulls, and $r_1,r_2$ are fresh independent uniform draws on $[0,1]$. Evaluate the objective after the move and update the two records. If every particle starts at the same point with zero velocity, what will make the first one move?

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
