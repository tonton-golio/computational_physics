# Nonlinear Systems

Each Newton step solves a [linear system](./linear-equations) with the current Jacobian.

## Key results

* Multidimensional Newton's method is just 1D Newton with division replaced by solving a linear system — the structure is identical, only the cost changes.
* Computing the full Jacobian costs $O(n^2)$ function evaluations via finite differences; for large $n$, this alone is prohibitive, which is why quasi-Newton methods matter.
* Broyden's update is the principle of minimum change: update the Jacobian approximation only along the direction where you just learned something, and leave everything else alone.
* The secant condition gives $n$ equations for $n^2$ unknowns — every quasi-Newton method encodes an assumption about what to do with the remaining freedom.

## Fixed Point Iteration (Recap)

For a smooth fixed-point map, $\|g^{\prime}(x^*)\|<1$ suffices for local convergence. A vanishing Jacobian gives at least quadratic convergence for a twice continuously differentiable map.

## Newton's Method

Take a point, take the tangent, your new point is where the tangent hits zero. In 1D:

$$f'(x_k) \Delta x_{k+1} = -f(x_k)$$

*At each step, pretend the world is linear, solve the linear problem, take the step.*

$$ g(x) = x - \frac{f(x)}{f'(x)} \implies g'(x^*) = 0 \text{ when } f(x^*)=0$$

## Quasi-Newton/Secant Methods

These replicate Newton's properties without evaluating the derivative. In higher dimensions, you don't want to compute the Jacobian — it's a massive matrix.

$$f'(x) \approx \frac{f(x_k) - f(x_{k-1})}{x_k - x_{k-1}}$$

*Instead of knowing the exact slope, estimate it from the last two points. You lose a bit of convergence speed but save a huge amount of computation.*

## Interactive Visualizations

### Newton's Method in 1D: Cobweb Diagram

Explore Newton's method interactively. Select functions, adjust `x_0`, and step through iterations:

[[simulation newton-1d]]

### 2D Nonlinear: Contour Descent and Basins of Attraction

Compare Gradient Descent and Newton's method on the Himmelblau function (four minima). Toggle basins to see which starting points lead where:

[[simulation himmelblau-2d]]

## Going to Higher Dimensions

For $F:\mathbb R^n\to\mathbb R^n$, entry $(i,j)$ of the Jacobian is $\partial F_i/\partial x_j$.

n-dimensional Newton:
$$F'(x_k) \Delta x_{k+1} = - F(x_k)$$

*Each Newton step in n dimensions requires solving a [linear system](./linear-equations). The Jacobian is the coefficient matrix, $-F(x_k)$ is the right-hand side.*

How expensive is computing the Jacobian? For $n$ unknowns, the Jacobian has $n^2$ entries. Using finite differences, that's $n$ extra function evaluations per step. For $n = 1000$, that's 1000 extra evaluations — which is why quasi-Newton methods are so valuable.

## Broyden's Secant Method

Write $s_k=x_{k+1}-x_k$ and $y_k=F(x_{k+1})-F(x_k)$. A Jacobian approximation $B_{k+1}$ should satisfy the secant equation $B_{k+1}s_k=y_k$. For $s_k\ne0$, Broyden’s rank-one update is

$$
B_{k+1}=B_k+\frac{(y_k-B_k s_k)s_k^T}{s_k^T s_k}.
$$

The correction vanishes on vectors perpendicular to $s_k$. Among matrices satisfying the secant equation, this one minimizes $\|B_{k+1}-B_k\|_F$.

### Working with the inverse

If $B_{k+1}$ is invertible, its inverse satisfies $B_{k+1}^{-1}y_k=s_k$. A minimum-change update applied directly to the inverse generally gives a different iteration.

Starting with $B_0=I$ gives the step $-F(x_0)$. For the objective $\|F(x)\|^2/2$, the negative gradient is $-F^{\prime}(x)^T F(x)$, which can point in a different direction.

## n-D to 1-D: Constrained Equations on a Curve

If you have $F: \mathbb{R}^m\to\mathbb{R}^n$ and $\gamma: \mathbb{R}\to\mathbb{R}^m$ (a parameterized curve), compose them: $F \circ \gamma: \mathbb{R}\to\mathbb{R}^n$.

For a straight line $\gamma(t) = x_0 + td$:
$$F_\gamma(t) = F(\gamma(t))^T d$$

> **Challenge.** Implement 2D Newton's method: solve $F(x,y) = (x^2 + y^2 - 1, \; x - y) = 0$ (intersection of circle and line). Start from $(2, 2)$ and watch it converge in ~5 steps. Print the Jacobian at each step to see how it guides you.

---

Root finding solves for a zero of $F(x)$. Smooth unconstrained optimization seeks a zero of $\nabla f(x)$ and checks whether it is a minimum.

## Questions

1. Newton's method in $n$ dimensions solves $F'(x_k)\Delta x = -F(x_k)$ at every step. Why solve instead of computing $[F'(x_k)]^{-1}$?
2. Broyden's update satisfies the secant equation but changes $B_k$ minimally. In what sense is "minimally"?
3. When would the first Broyden step with $B_0=I$ coincide with a gradient descent step?

## Challenge

Solve $F(x, y) = (x^2 - y - 1, \; x - y^3 + 1) = 0$ using both full Newton (exact Jacobian each step) and Broyden's method ($B_0 = I$). Record the error $\|F(x_k)\|$ at each iteration and plot convergence on a log scale. Compare the number of *function evaluations* (not just iterations) and explain which method is more efficient.
