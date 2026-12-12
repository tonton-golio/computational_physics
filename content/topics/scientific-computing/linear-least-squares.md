# Linear Least Squares

Suppose three sensors measure a moving object's position at different times. Two readings determine a straight line. The third reading usually misses it. Can you choose the line that makes the total squared error as small as possible?

For constant velocity, the prediction at time $t_i$ is $x_0+vt_i$. Collect the rows $(1,t_i)$ into a matrix $A$. Then $Ax$ contains all three predictions for $x=(x_0,v)^T$. The measured positions form a vector $b$.

## Key results

* At a least-squares solution, the residual is perpendicular to the column space of $A$. It vanishes for consistent data.
* Forming the normal equations $A^T A x = A^T b$ can therefore amplify roundoff.
* Householder reflections preserve vector norms.
* Orthogonal transformations reduce the problem to a triangular solve.

## Overdetermined Systems: m > n

You can only reach vectors in $Im(A)$. If $b$ isn't in the image, you're stuck — but you can get as close as possible.

### Orthogonal projection

Orthogonal decomposition separates the fitted component from the residual.

**Write** $\mathbb{R}^m = Im(A) \oplus Im(A)^\perp$

**Means** $b = \tilde{b} + b^\perp$, with $\tilde{b} \in Im(A)$ and $b^\perp \perp Im(A)$

$$||r||^2 = ||b-Ax||^2 = ||(\tilde{b}-Ax)+b^\perp||^2$$

Since these components are orthogonal, Pythagoras gives us:
$$ = ||\tilde{b}-Ax||^2 + || b^\perp ||^2$$

*The total error splits into a part we can control (by choosing x) and a part we can't. Minimize the first, accept the second.*

In the simulation, $b$ has length 2. Set **b out-of-plane** to $30^\circ$. The component perpendicular to the plane has length $2\sin(30^\circ)=1$. Change the angle between the columns. Their coefficients change, yet the residual length stays at 1. Check that the two dot products with the residual stay close to zero.

[[simulation geometric-projection]]

### Can a better fit teach you less?

Set **Noise** to zero and **Degree** to 1. All the points lie on $y=2.5x+1$. Turn on **Show Residuals**, then add noise. Each vertical segment represents one component of $r=y-Ac$. Squaring and adding their lengths gives the objective you just minimized.

[[simulation least-squares-demo]]

Keep the points fixed and raise **Degree** to 4. The quartic can always reproduce the line by setting its last three coefficients to zero, so its best training error can only stay the same or fall. Press **New Data** a few times. Which bends in the fitted curve survive? The data generator still uses the same straight line.

## The Normal Equations — and Why They're Dangerous

The residual being perpendicular to the image gives us:
$$A^T(b-Ax)=0 \implies A^TAx = A^Tb$$

Why worry about solving this smaller system? The singular values of $A$ measure the stretch along special input directions. The eigenvalues of $A^TA$ are their squares. For full column rank, the ratio of largest to smallest gives

$$
\kappa_2(A^TA)=\kappa_2(A)^2.
$$

At $\kappa_2(A)\approx10^8$, forming the normal equations can exhaust the precision of double arithmetic. QR uses rotations and reflections instead. An orthogonal matrix preserves lengths because $\|Q^T v\|^2=v^T QQ^T v=v^Tv$. This lets us simplify the equations while keeping every residual length unchanged.

## Building a Least Squares Algorithm

**Goal:** Construct the effect of $Q^T$ such that $Q^T A = R$, where $R$ has zeros below the diagonal.

### Householder reflection

A Householder reflection maps the active column $a$ to a multiple of the first coordinate vector. It preserves lengths and inner products.

**Building blocks:** We need _unitary_ operations that don't change vector lengths: rotations, reflections.

**The construction:**
1. **Set up the mirror.** Reflect column $a$ onto $\alpha e_1$, where $\alpha = -\operatorname{copysign}(1,a_1)\|a\|$ for numerical stability.
2. **Bounce the light.** $Ha = a - 2P_v a$, where $H = I - 2P_v$
3. **Find the mirror's orientation.** The projection operator is $P_v = \frac{vv^T}{v^Tv}$, and $v \propto a - \alpha e_1$.

A Householder reflection eliminates a column below the diagonal in one operation. A Givens rotation eliminates one entry at a time.

## Code

For a real matrix with full column rank and a vector right-hand side, apply each reflection to both the matrix and the data. The trailing entries of the transformed data give the residual norm.

```python
import numpy as np

def householder_qr(A, b):
    R = np.array(A, dtype=float, copy=True)
    y = np.array(b, dtype=float, copy=True)
    for k in range(R.shape[1]):
        v = R[k:, k].copy()
        if not np.any(v[1:]):
            continue
        v[0] += np.copysign(np.linalg.norm(v), v[0])
        v /= np.linalg.norm(v)
        block = R[k:, k:]
        block -= 2 * np.outer(v, v @ block)
        y[k:] -= 2 * v * (v @ y[k:])
    return R, y

def least_squares(A, b):
    R, y = householder_qr(A, b)
    n = R.shape[1]
    x = np.empty(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - R[i, i+1:n] @ x[i+1:]) / R[i, i]
    return x, np.linalg.norm(y[n:])
```

> **Challenge.** Generate 20 noisy data points from $y = 2x + 3 + \text{noise}$. Compare the coefficients and residual norm from your solver with those from NumPy.

---

## Questions

1. You have 100 measurements and want to fit a degree-3 polynomial. How many columns does $A$ have, how many rows, and why is the system overdetermined?
2. The normal equations give the same mathematical answer as QR. So why do numerical analysts insist on QR?
3. The residual of a least-squares solution is perpendicular to the image of $A$. What does this mean geometrically?

## Challenge

Fit a degree-10 polynomial to 12 evenly spaced samples of $\sin x$ on $[0,\pi]$. Compare residuals from the normal equations and Householder QR. Compute the condition numbers of $A$ and $A^TA$, then repeat with Chebyshev nodes.
