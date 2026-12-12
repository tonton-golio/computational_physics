# Linear Least Squares

For a full-column-rank matrix, the normal equations square the two-norm [condition number](./bounding-errors). QR avoids that amplification.

## Key results

* At a least-squares solution, the residual is perpendicular to the column space of $A$. It vanishes for consistent data.
* Forming the normal equations $A^T A x = A^T b$ can therefore amplify roundoff.
* Householder reflections preserve vector norms.
* Orthogonal transformations reduce the problem to a triangular solve.

## Overdetermined Systems: m > n

You can only reach vectors in $Im(A)$. If $b$ isn't in the image, you're stuck — but you can get as close as possible.

### Orthogonal projection

Orthogonal decomposition separates the fitted component from the residual.

**Write** $\mathbb{C}^m = Im(A) \oplus Im(A)^\perp$

**Means** $b = \tilde{b} + b^\perp$, with $\tilde{b} \in Im(A)$ and $b^\perp \perp Im(A)$

$$||r||^2 = ||b-Ax||^2 = ||(\tilde{b}-Ax)+b^\perp||^2$$

Since these components are orthogonal, Pythagoras gives us:
$$ = ||\tilde{b}-Ax||^2 + || b^\perp ||^2$$

*The total error splits into a part we can control (by choosing x) and a part we can't. Minimize the first, accept the second.*

**So:** the residual of least squares is perpendicular to $Im(A)$.

[[simulation geometric-projection]]

## The Normal Equations — and Why They're Dangerous

The residual being perpendicular to the image gives us:
$$A^T(b-Ax)=0 \implies A^TAx = A^Tb$$

$A^TA$ is a nice small square matrix. But here's the catch: $\text{COND}(A^TA) = \text{COND}(A)^2$.

For full column rank, $\kappa_2(A^TA)=\kappa_2(A)^2$. If $\kappa_2(A)\approx10^8$, forming the normal equations can lose all the meaningful digits in double precision. QR avoids forming this product.

Why does multiplying by $Q^T$ not mess up the condition number, but multiplying by $A^T$ does? Because $Q$ is orthogonal — it's a pure rotation that doesn't stretch anything. Multiplying by $Q^T$ is like turning your head to look at the problem from a different angle. Multiplying by $A^T$ is like squishing the problem through a funnel.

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
