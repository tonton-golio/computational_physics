# Nonlinear Systems

Each Newton step solves a [linear system](./linear-equations) with the current Jacobian.

## Key results

* Multidimensional Newton's method is just 1D Newton with division replaced by solving a linear system — the structure is identical, only the cost changes.
* A dense Jacobian has $n^2$ entries. Each extra forward difference evaluates the entire vector function and gives one column, so you need $n$ extra calls.
* Broyden's update is the principle of minimum change: update the Jacobian approximation only along the direction where you just learned something, and leave everything else alone.
* The secant condition gives $n$ equations for $n^2$ unknowns — every quasi-Newton method encodes an assumption about what to do with the remaining freedom.

## Fixed Point Iteration (Recap)

For a smooth fixed-point map, $\|g^{\prime}(x^*)\|<1$ suffices for local convergence. A vanishing Jacobian gives at least quadratic convergence for a twice continuously differentiable map.

## Newton's Method

Take a point, take the tangent, your new point is where the tangent hits zero. In 1D:

$$f'(x_k) \Delta x_{k+1} = -f(x_k)$$

*At each step, pretend the world is linear, solve the linear problem, take the step.*

$$ g(x) = x - \frac{f(x)}{f'(x)} \implies g'(x^*) = 0 \text{ when } f(x^*)=0,\ f'(x^*)\ne0$$

## Quasi-Newton/Secant Methods

These replicate Newton's properties without evaluating the derivative. In higher dimensions, you don't want to compute the Jacobian — it's a massive matrix.

$$f'(x) \approx \frac{f(x_k) - f(x_{k-1})}{x_k - x_{k-1}}$$

*Instead of knowing the exact slope, estimate it from the last two points. You lose a bit of convergence speed but save a huge amount of computation.*

## Interactive Visualizations

### Newton's method in one dimension

Choose $x^2-2$ and set $x_0=1$. The first tangent has slope 2 and passes through $(1,-1)$, so it crosses zero at 1.5. Press **Step** and compare the next correction with the first.

[[simulation newton-1d]]

### 2D Nonlinear: Contour Descent and Basins of Attraction

The Himmelblau function $f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2$ has four minima. Check $(3,2)$ by substituting it into both squares. Now start at $(2.5,2)$, step through each method and compare the paths. Newton solves $\nabla f=0$, so a stationary point could also be a saddle or a maximum. The basin map labels the closest of the four minima after a finite run. Check the final function value before declaring convergence.

[[simulation himmelblau-2d]]

## Going to Higher Dimensions

For $F:\mathbb R^n\to\mathbb R^n$, entry $(i,j)$ of the Jacobian is $\partial F_i/\partial x_j$.

n-dimensional Newton:
$$F'(x_k) \Delta x_{k+1} = - F(x_k)$$

*Each Newton step in n dimensions requires solving a [linear system](./linear-equations). The Jacobian is the coefficient matrix, $-F(x_k)$ is the right-hand side.*

Try one Newton step below. Treat $A$ as the current Jacobian and $b$ as the negative residual. Press **Solve Ax = b**. The solution is a correction $\Delta x$ to add to your current guess. Now double all three entries of $b$ and solve again. What happens to the correction? What stays fixed in $L$ and $U$?

[[simulation lu-decomposition]]

With the same Jacobian, doubling the right-hand side doubles the step. At the next iterate the Jacobian generally changes, so you have to factor it again. Reusing the old factors saves work but changes the method.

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

To turn the vector residual into a single number, measure its squared length along a straight line $\gamma(t)=x_0+td$. The chain rule gives

$$
\begin{aligned}
\phi(t)&=\tfrac12\|F(\gamma(t))\|^2,\\
\phi'(t)&=F(\gamma(t))^T F'(\gamma(t))d.
\end{aligned}
$$

*The Jacobian maps a direction in the input space into a change in the residual.* A zero derivative means the squared residual is stationary along this line. The residual itself could still be large.

> **Challenge.** Implement 2D Newton's method: solve $F(x,y) = (x^2 + y^2 - 1, \; x - y) = 0$ (intersection of circle and line). Start from $(2, 2)$ and watch it converge in ~5 steps. Print the Jacobian at each step to see how it guides you.

---

Root finding solves for a zero of $F(x)$. Smooth unconstrained optimization seeks a zero of $\nabla f(x)$ and checks whether it is a minimum.

## Questions

1. Newton's method in $n$ dimensions solves $F'(x_k)\Delta x = -F(x_k)$ at every step. Why solve instead of computing $[F'(x_k)]^{-1}$?
2. Broyden's update satisfies the secant equation but changes $B_k$ minimally. In what sense is "minimally"?
3. When would the first Broyden step with $B_0=I$ coincide with a gradient descent step?

## Challenge

Solve $F(x, y) = (x^2 - y - 1, \; x - y^3 + 1) = 0$ using both full Newton (exact Jacobian each step) and Broyden's method ($B_0 = I$). Record the error $\|F(x_k)\|$ at each iteration and plot convergence on a log scale. Compare the number of *function evaluations* (not just iterations) and explain which method is more efficient.
