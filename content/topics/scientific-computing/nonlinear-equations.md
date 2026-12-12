# Nonlinear Equations

A nonlinear equation can have several roots or none. A bracketing interval or an initial estimate determines which root an iteration can find.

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

(Note: use $m = a + \frac{b-a}{2}$, not $\frac{a+b}{2}$, to avoid floating-point overflow.)

```python
def bisection(f, a, b, tolerance):
    n_steps = int(np.ceil(np.log2((b - a) / tolerance)))
    S_a = np.sign(f(a))
    for i in range(n_steps):
        m = a + (b - a) / 2      # midpoint without overflow
        S_m = np.sign(f(m))
        if S_m == S_a:
            a = m                 # root is in right half
        else:
            b = m                 # root is in left half
    return m
```

*Bisection gains exactly one bit of accuracy per step. Slow but sure — the tortoise of root-finding.*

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

Picture a drunkard trying to walk home. He starts somewhere, takes a step according to some rule, and ends up somewhere new. If the rule is a contraction — each step brings him closer regardless of where he is — he's guaranteed to stumble through his front door. That's fixed-point iteration.

We use _Banach's fixed point theorem_: if $g$ is a contraction on a closed set $S$ (meaning $\|g(x) - g(x')\| \leq c\|x - x'\|$ for some $c < 1$), then $g(x) = x$ has a unique solution, and iterating $x_{k+1} = g(x_k)$ from any starting point in $S$ will find it.

*If every step brings points closer together, all roads lead to Rome.*

How do you know if your choice of $g$ will converge? Check the derivative at the fixed point. If $|g'(x^*)| < 1$, it converges. If $|g'(x^*)| = 0$, you've hit the jackpot — quadratic convergence.

The error analysis (1D): by the Mean Value Theorem, $|e_{k+1}| = |g'(\theta)||e_k|$ for some $\theta$ between $x_k$ and $x^*$. If $|g'|$ is bounded by $c < 1$ near the root, each step shrinks the error.

If $g'(x^*) = 0$, Taylor expanding gives $|e_{k+1}| \leq |g''(\theta)||e_k|^2$ — quadratic convergence.

## Newton's Method

Here's the trick that makes quadratic convergence happen automatically:

$$ x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)} $$

*At each step, replace the curve with its tangent line, and go where the tangent crosses zero. Repeat.*

Watch the beautiful part: set $g(x) = x - f(x)/f'(x)$ and compute $g'(x)$. At the root where $f(x^*) = 0$, you get $g'(x^*) = 0$, which is exactly the condition for quadratic convergence. It happens automatically.

You have to start close enough, but once you do it converges like wildfire.

> **Challenge.** Implement Newton's method in 3 lines of Python and find $\sqrt{2}$ by solving $f(x) = x^2 - 2 = 0$. Start from $x_0 = 1$. Print the error at each step and verify it roughly squares each time.

---

[[simulation basins-of-attraction]]

## What Comes Next

One-dimensional root-finding already reveals the full drama: the tension between global reliability and local speed, and the role of the derivative as the key to fast convergence. In $n$ dimensions, the derivative becomes a Jacobian matrix, and each Newton step requires solving a linear system — exactly what we studied in the linear equations lesson.

## Check Your Understanding

1. Bisection on $[0, 10]$ has run for 20 steps. What's the maximum possible distance between the current midpoint and the true root?
2. Newton's method achieves quadratic convergence because $g'(x^*) = 0$. Explain in your own words why this makes the error square each step.
3. Try Newton's method on $f(x) = x^2$ starting from $x_0 = 1$. What happens, and why is convergence slower than for a simple root?

## Challenge

Implement both bisection and Newton's method to find all roots of $f(x) = x^5 - 5x^3 + 4x$ on $[-3, 3]$. First plot the function to identify brackets. Then try three different starting points for Newton and see which root each one finds. Are there starting points where Newton diverges entirely?
