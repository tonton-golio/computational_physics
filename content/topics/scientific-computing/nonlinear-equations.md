# Nonlinear Equations

With multiple roots, the bracket or starting point can determine which root an iteration finds.

## Root finding in one dimension

For a scalar equation $f(x)=0$, a solver seeks an input at which the function vanishes. For a system $F(x)=0$, several residuals must vanish together.

## How many solutions?

Globally, *anything is possible*. $e^{-x} = 0$ has none. $\sin(x) = 0$ has infinitely many.

If $f$ is continuous on an interval and takes opposite signs at its endpoints, the intermediate value theorem guarantees at least one root inside. A root of even multiplicity need not change the sign.

## General Algorithm Construction

Here's a powerful recipe for inventing algorithms:
1. Find an invariant that guarantees a solution exists in your search space
2. Design an operation that preserves that invariant and shrinks the search space

*First make sure you're looking in the right place, then systematically make that place smaller. Euclid did this thousands of years ago.*

## Bisection Method

**Step 1:** Establish the invariant: $a<b$ and $\text{sign}(f(a)) \neq \text{sign}(f(b))$. The function crosses zero somewhere in there. We're sure of it.

**Step 2:** Cut in half: $m = a + \frac{b-a}{2}$ and evaluate $S_m = \text{sign}(f(m))$

**Step 3:** Keep the half that still brackets the root.

The code below handles a root at either endpoint, an exact midpoint hit, and a starting interval that is already narrow enough. Assume finite function values and an interval width that fits in floating point.

```python
def bisection(f, a, b, tolerance):
    if not a < b or not tolerance > 0:
        raise ValueError("Check interval and tolerance")
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if (fa > 0) == (fb > 0):
        raise ValueError("Expected opposite signs at the endpoints")

    while (b - a) / 2 > tolerance:
        mid = a + (b - a) / 2
        if mid == a or mid == b:
            raise ArithmeticError("No representable midpoint")
        fm = f(mid)
        if fm == 0:
            return mid
        if (fm > 0) == (fa > 0):
            a, fa = mid, fm
        else:
            b = mid
    return a + (b - a) / 2
```

After $k$ cuts the bracket has width $(b_0-a_0)/2^k$. Its midpoint is at most half that distance from a root still inside. The code stops as soon as this bound meets your tolerance.

## Conditioning

If a function has a steep slope near the root, the root is easy to find (well-conditioned). If the function barely grazes zero, the root is hard to pin down. The absolute conditioning of root-finding is $\left|\frac{1}{f'(x)}\right|$.

## Convergence

$e_{k} = x_k - x^*$. We measure convergence by how many significant bits we gain per step.

For a sequence converging to a root, the order $r$ satisfies
$$
\lim_{k\to\infty}\frac{|e_{k+1}|}{|e_k|^r}=c.
$$

Linear convergence has $r=1$ and $0<c<1$. Bisection halves the bracket width at every step. Quadratic convergence has $r=2$ and $0<c<\infty$. Newton's method typically converges quadratically near a simple root when the function is sufficiently smooth.

## Fixed Point Solvers

A fixed point is unchanged by the iteration. Contraction gives a sufficient condition for convergence.

**Banach’s fixed point theorem.** If $g$ maps a nonempty closed set $S$ in Euclidean space into itself and $\|g(x) - g(x')\| \leq c\|x - x'\|$ for some $c < 1$, then $g(x) = x$ has a unique solution. Iteration $x_{k+1} = g(x_k)$ converges to it from any point in $S$.

For a smooth scalar map $g$, the condition $|g'(x^*)| < 1$ ensures local convergence. If $|g'(x^*)| = 0$, convergence is at least quadratic.

The error analysis (1D): by the Mean Value Theorem, $|e_{k+1}| = |g'(\theta)||e_k|$ for some $\theta$ between $x_k$ and $x^*$. If $|g'|$ is bounded by $c < 1$ near the root, each step shrinks the error.

If $g^{\prime}(x^*)=0$ and $g$ is twice continuously differentiable, Taylor’s theorem gives $|e_{k+1}|=\tfrac12|g^{\prime\prime}(\theta)|\,|e_k|^2$ for some $\theta$ between $x_k$ and $x^*$.

## Newton's Method

$$ x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)} $$

*At each step, replace the curve with its tangent line, and go where the tangent crosses zero. Repeat.*

For a simple root, the Newton map $g(x)=x-f(x)/f^{\prime}(x)$ has $g^{\prime}(x)=f(x)f^{\prime\prime}(x)/f^{\prime}(x)^2$. Thus $g^{\prime}(x^*)=0$.

You have to start close enough, but once you do it converges like wildfire.

> **Challenge.** Implement Newton's method in 3 lines of Python and find $\sqrt{2}$ by solving $f(x) = x^2 - 2 = 0$. Start from $x_0 = 1$. Print the error at each step and verify it roughly squares each time.

---

What if the starting point is complex? For $z^3-1=0$, Newton's update simplifies to

$$
z_{\rm next}=\frac{2z}{3}+\frac{1}{3z^2}.
$$

Near zero the second term can send a point far away in one step. The map colors each starting point by the root it reaches. Compare **Max iterations** at 10 and 50. Previously unresolved points can acquire a color when the solver has more time. Now try $z^4-1$. Can you predict the rotational symmetry of the new basins?

[[simulation basins-of-attraction]]

In $n$ dimensions, a Newton step replaces scalar division with a linear solve involving the Jacobian.

## Questions

1. Bisection on $[0, 10]$ has run for 20 steps. What's the maximum possible distance between the current midpoint and the true root?
2. Newton's method achieves quadratic convergence because $g'(x^*) = 0$. Explain in your own words why this makes the error square each step.
3. Try Newton's method on $f(x) = x^2$ starting from $x_0 = 1$. What happens, and why is convergence slower than for a simple root?

## Challenge

Implement both bisection and Newton's method to find all roots of $f(x) = x^5 - 5x^3 + 4x$ on $[-3, 3]$. First plot the function to identify brackets. Then try three different starting points for Newton and see which root each one finds. Are there starting points where Newton diverges entirely?
