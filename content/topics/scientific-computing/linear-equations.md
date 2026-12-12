# Linear Equations

The [condition number](./bounding-errors) bounds how strongly perturbations can affect a linear system’s solution.

## Key results

* Once bases are chosen, an $m\times n$ matrix represents a linear map from $n$ dimensions to $m$.
* Dense LU factorization costs $O(n^3)$. Each subsequent solve costs $O(n^2)$.
* To solve $Ax=b$, factor $A$ and use triangular solves. Forming the full inverse usually costs more.
* The condition number bounds the amplification of relative data errors.

## Why Linear Systems Matter

Each step of Newton’s method for a nonlinear system requires a linear solve.

## From Abstract Linear Systems to Matrices

A map $F:X\to Y$ is **linear** if $F(ax+bx^{\prime})=aF(x)+bF(x^{\prime})$ for all vectors and scalars.

Linear functions and matrices are the same thing (in finite dimensions, once bases are chosen):
* Pick a basis $\{e_{1}, e_2, \dots e_n\}$ for $X$, so any $x \in X$ can be written uniquely as $x = a_1e_1 + \dots + a_n e_n$
* Pick a basis $\{f_{1}, f_2, \dots f_m\}$ for $Y$
* Then $F(e_j)=b_{1j}f_1 + \dots + b_{mj}f_m$
* Expand everything out:
	$$ F(x) = \sum_{i=1}^m f_i \left(\sum_{j=1}^n a_j b_{ij} \right) $$
	That thing on the right is just a matrix product.

For an orthonormal output basis the entries are $b_{ij}=\langle f_i,F(e_j)\rangle$. For a general basis use the corresponding dual vectors.

The coordinate map is $B:\mathbb C^n\to\mathbb C^m$.

### How to solve linear systems

Find all $x \in X$ such that $F(x) = y$:
1. Pick basis sets for $X$ and $Y$
2. Write down matrix $F$ and RHS $y$ in those bases
3. Solve the matrix equation $Fx=y$
4. Reconstruct the vector from its coordinates in the input basis.

## Existence of Solutions

Today we use the case where $m=n$ (square matrix). Three cases:

* **$F$ is non-singular**: $Im(F) = Y$, $Rank(\underline{F}) = n$, $det(\underline{F}) \neq 0$, trivial kernel, unique solution exists
* **$F$ is singular**, $y \not\in Im(F)$: no solutions
* **$F$ is singular**, $y \in Im(F)$: infinitely many solutions (add anything from the kernel)

Now the real question: even when exact solutions exist, are they *stable*?

## Condition Number Interactive Demo

Imagine two unit columns, $a_1$ and $a_2$, separated by an angle $\theta$. Add $t$ to the first solution coefficient and subtract $t$ from the second. The change in the predicted data is $t(a_1-a_2)$, with length $2|t|\sin(\theta/2)$. Nearly parallel columns let very different solutions produce almost identical readings.

Set **Perturbation size** to 0.01 and reduce the angle from $90^\circ$ to $1^\circ$. Here the original data point along $a_1+a_2$ and the perturbation points along $a_1-a_2$. The amplification is $\cos(\theta/2)/\sin(\theta/2)$, rising from 1 to about 115. Compare that with the readout.

[[simulation condition-number-demo]]

## Sensitivity of a Linear System

Nearly parallel rows make a square system ill-conditioned. Row scaling matters too. Even the diagonal matrix $\operatorname{diag}(1,10^{-8})$ has $\kappa_2=10^8$.

## Interactive Gaussian Elimination and LU Decomposition

Press **Reset** to inspect the first pivot. Why is it a problem? Step through the row operations and watch the right-hand side change along with the coefficients. Once the bottom row contains only one unknown, which variable can you solve next?

[[simulation gaussian-elim-demo]]

The next example keeps a record of each elimination. With the default matrix, removing the 5 below the first pivot requires subtracting five times the first row. Look for that multiplier in $L$ as the corresponding entry in $U$ becomes zero.

[[simulation lu-decomp-demo]]

## Building the Algorithms

We want to transform $Ax = b$ into $x$ using operations that are linear, invertible, and cheap.

**Fundamental Property:** if $M$ is invertible, then $MAx = Mb$ has the same solutions as $Ax=b$. Multiplying both sides by the same invertible matrix doesn't change the answer — like weighing something on a different scale.

Partial pivoting permutes rows before elimination. For $PA=LU$, first solve $Ly=Pb$, then $Ux=y$. The example below omits pivoting and requires nonzero pivots.

The strategy:
1. Factor $A = LU$ (lower and upper triangular)
2. Each step, zero out one column below the diagonal using row scaling and subtraction
3. Both operations are linear and invertible

## lu_factorize

```python
import numpy as np

def lu_factorize(M):
    """
    Factorize M such that M = LU
    Split the matrix into a lower triangle and an upper triangle.
    """
    m, U = M.shape[0], M.astype(float)
    L = np.eye(M.shape[0])  # start with identity
    for j in range(m-1):
        if U[j, j] == 0:
            raise ValueError(f"Zero pivot at position ({j},{j}). Use partial pivoting for stability.")
        for i in range(j+1, m):
            scalar    = U[i, j] / U[j, j]  # how much of row j to subtract
            U[i]     -= scalar * U[j]       # eliminate the entry below the pivot
            L[i, j]   = scalar              # remember the multiplier for later

    if U[-1, -1] == 0:
        raise ValueError("Singular matrix")
    return L, U
```

## forward_substitute

After $LU$ factorization, solve $Ly = b$ by **forward substitution**. The first equation determines $y_1$, the second determines $y_2$, and the process continues down the rows.

```python
def forward_substitute(L, b):
    """
    Solve Ly = b by peeling off one layer at a time.
    """
    y = np.zeros(np.shape(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i] @ y) / L[i, i]  # peel off the next layer
    return y
```

## backward_substitute

Then $Ux = y$ goes the other direction — start from the last equation and work backwards:

```python
def backward_substitute(U, y):
    """
    Solve Ux = y by working from the bottom up.
    """
    x = np.zeros(np.shape(y))
    for i in range(1, 1 + len(x)):
        x[-i] = (y[-i] - U[-i] @ x) / U[-i, -i]  # unwrap from the inside out
    return x
```

## solve_lin_eq

```python
def solve_lin_eq(M, z):
    """The full solve: factorize, then unwrap twice."""
    L, U = lu_factorize(M)
    y = forward_substitute(L, z)
    return backward_substitute(U, y)
```

> **Challenge.** Build a 5x5 random matrix in NumPy. Solve $Ax = b$ using your own `solve_lin_eq` and compare with `np.linalg.solve`. How many digits agree? Now make the matrix nearly singular (e.g., make two rows almost identical) and try again. Watch the digits evaporate.

## Conditioning and Error Analysis

Consider $Ax=b$. Each equation $a_{i1}x_1 + a_{i2}x_2 + \dots + a_{in}x_n = b_i$ defines a hyperplane.

In 2D, two equations define two lines. The intersection is the solution. Now add uncertainty: $||\Delta b||_\infty < \delta$. Those lines become ribbons, and the solution becomes a region. Nearly parallel lines? That region is enormous. That's ill-conditioning, visible right there in the geometry.

### Error bounds:

$A(x+\Delta x) = (b+\Delta b)$ implies:

$$\frac{||\Delta x||}{||x||} \leq \text{COND}(A) \frac{||\Delta b||}{||b||}$$

*The relative error in your solution is at most COND(A) times the relative error in your data. If COND(A) = 1000 and your data has 0.1% error, your solution could have up to 100% error.*

Use `np.linalg.cond(A)` for the 2-norm condition number. The actual error also depends on the perturbation direction.

---

## Questions

1. You solve $Ax = b$ using LU decomposition and get a residual $\|b - A\hat{x}\|$ that is nearly zero, yet the true error $\|x - \hat{x}\|$ is large. What property of $A$ makes this possible?
2. Forward substitution solves $Ly = b$ top to bottom; backward substitution solves $Ux = y$ bottom to top. Why does the triangular structure make each step trivial?
3. Two nearly parallel lines in 2D give a large condition number. Explain this geometrically.

## Challenge

Construct a family of $n \times n$ matrices parameterized by an angle $\theta$ whose rows are unit vectors that all point nearly in the same direction (angle $\theta$ between adjacent rows). Compute the condition number and the relative error in $x$ as a function of $\theta$ for $\theta \in [0.01°, 90°]$. At what angle does the system become effectively unsolvable in double precision?
