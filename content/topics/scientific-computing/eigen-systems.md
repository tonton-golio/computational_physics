# Eigenvalue Problems

A matrix scales each eigenvector by its eigenvalue. A real matrix can lack real eigenvectors.

## Key results

* Multiplying a real eigenvector by its matrix can stretch it, reverse it or send it to zero.
* A unique dominant eigenvalue in magnitude can make repeated multiplication reveal its direction, provided the initial vector has a component along it.
* Rayleigh quotient iteration converges locally at least cubically near a simple eigenpair of a Hermitian matrix.
* QR iteration preserves the eigenvalues as it changes the basis. In real arithmetic, a conjugate pair can remain in a two-by-two block.

$$
Ax = \lambda x
$$

Where $A$ is the operator, $x$ an eigenvector, and $\lambda$ an eigenvalue. The question: **How do we find them?**

[[simulation eigen-transformation]]

## Why Eigenvalues Matter

* **Quantum mechanics**: Energy levels are eigenvalues of the Hamiltonian
* **Vibrations**: Natural frequencies of structures
* **Stability analysis**: Behavior near equilibrium
* **PCA**: Dimensionality reduction in data science
* **PageRank**: Largest eigenvector of the web graph

*Every time you ask "what are the natural modes of this system?" you're asking an eigenvalue question.*

---

## Mathematical Foundations

### The Characteristic Polynomial

$(A-\lambda I)x = 0$ has non-trivial solutions iff $\det(A-\lambda I) = 0$.

*Eigenvalues are values of $\lambda$ that make $(A - \lambda I)$ singular.*

[[simulation characteristic-polynomial]]

### Eigenspaces and Multiplicity

The characteristic polynomial has degree $n$, so exactly $n$ complex roots (counting multiplicity). Two types of multiplicity matter:
1. **Algebraic**: How many times $\lambda_i$ appears as a root
2. **Geometric**: Dimension of the eigenspace $E_\lambda$

Key: geometric $\leq$ algebraic.

### Defective vs Non-Defective

* **Non-defective**: complete eigenbasis exists. You can diagonalize: $A = T\Lambda T^{-1}$. Computing $A^{100}$? Just compute $\lambda_i^{100}$.
* **Defective**: not enough eigenvectors. Life is harder.

Non-defectiveness is guaranteed if $A$ is normal ($A^H A = AA^H$), or all eigenvalues are distinct, or $A$ is Hermitian ($A=A^H$, best case — orthonormal eigenbasis).

[[simulation hermitian-demo]]

---

## Part I: Simple Methods (one eigenvalue at a time)

### The Power Method — the laziest eigenvalue finder

Assume $A$ is diagonalizable with $|\lambda_1|>|\lambda_2|\ge\cdots$ and the initial vector has nonzero coefficient along the first eigenvector.

Order eigenvalues by magnitude: $|\lambda_1| \geq |\lambda_2| \geq \dots$

After $k$ multiplications:
$$A^k x = \lambda_1^k \left(\tilde{x}_1 t_1 + \tilde{x}_2 \left(\frac{\lambda_2}{\lambda_1}\right)^k t_2 + \dots\right)$$

The ratios $(\lambda_i/\lambda_1)^k \to 0$, so only the dominant eigenvector survives. Convergence rate: $O(|\lambda_2/\lambda_1|^k)$.

[[simulation power-method-animation]]

```python
import numpy as np

def power_iterate(A, x0, tol=1e-10, max_iter=1000):
    """
    The laziest eigenvalue finder: just keep multiplying and normalizing.
    """
    x = x0 / np.linalg.norm(x0)

    for i in range(max_iter):
        y = A @ x                       # multiply by A
        x_new = y / np.linalg.norm(y)   # normalize so it doesn't blow up

        eigenvalue = x_new.conj() @ A @ x_new  # Rayleigh quotient

        if np.linalg.norm(A @ x_new - eigenvalue * x_new) < tol:
            return eigenvalue, x_new, i + 1

        x = x_new

    return eigenvalue, x, max_iter
```

**Limitations:** Only finds the dominant eigenvalue. Fails if it's not unique. Slow when $|\lambda_1| \approx |\lambda_2|$.

---

### Inverse Iteration — finding eigenvalues near a target

Apply the power method to $(A - \sigma I)^{-1}$. Its eigenvalues are $(\lambda_i - \sigma)^{-1}$, so the eigenvalue closest to $\sigma$ becomes dominant.

*Flip the spectrum inside-out. The one you care about becomes the biggest.*

```python
def inverse_iterate(A, sigma, x0, tol=1e-10, max_iter=1000):
    """
    Flip the spectrum so the one you want becomes dominant.
    """
    n = len(A)
    x = x0 / np.linalg.norm(x0)
    A_shifted = A - sigma * np.eye(n)

    for i in range(max_iter):
        y = np.linalg.solve(A_shifted, x)  # solve instead of invert
        x_new = y / np.linalg.norm(y)
        eigenvalue = x_new.conj() @ A @ x_new

        if np.linalg.norm(A @ x_new - eigenvalue * x_new) < tol:
            return eigenvalue, x_new, i + 1
        x = x_new

    return eigenvalue, x, max_iter
```

[[simulation inverse-iteration]]

---

### Rayleigh Quotient Iteration — cubic convergence

The **Rayleigh quotient** $\lambda_R(x)=x^H A x/(x^H x)$ minimizes $\|Ax-\lambda x\|_2$ over $\lambda$ for fixed nonzero $x$.

*Project $A$ onto the direction of $x$ to get your best guess for the eigenvalue.*

Use the Rayleigh quotient of the current iterate as the next shift. Check the residual $\|Ax-\lambda x\|$ first. A singular shifted matrix by itself doesn't prove success. For $A=\operatorname{diag}(1,2,3)$, the direction $(1,0,1)$ has quotient 2 even though it isn't an eigenvector. If a solve fails before the residual is small, try a nearby shift.

Near a simple eigenpair of a Hermitian matrix the eigenvalue error is quadratic in the angle error. The shifted inverse step multiplies the angle error by a factor of that same quadratic order.

```python
def rayleigh_quotient_iteration(A, x0, tol=1e-12, max_iter=100):
    """
    Cubic convergence — the shift chases the eigenvalue in a virtuous spiral.
    """
    n = len(A)
    x = x0 / np.linalg.norm(x0)
    eigenvalue = x.conj() @ A @ x

    for i in range(max_iter):
        if np.linalg.norm(A @ x - eigenvalue * x) < tol:
            return eigenvalue, x, i
        A_shifted = A - eigenvalue * np.eye(n)
        y = np.linalg.solve(A_shifted, x)
        x_new = y / np.linalg.norm(y)
        eigenvalue_new = x_new.conj() @ A @ x_new

        x = x_new
        eigenvalue = eigenvalue_new

    return eigenvalue, x, max_iter
```

[[simulation rayleigh-convergence]]

| Method | Convergence | Finds |
|--------|------------|-------|
| Power Method | Linear | Dominant $\lambda$ |
| Inverse Iteration | Linear | $\lambda$ near shift |
| Rayleigh Quotient | **Cubic** (Hermitian) | Single $\lambda$ |

Why do the first two curves below look straight on a logarithmic axis? Multiplying the error by a fixed factor $c$ adds the same $\log c$ at each step. Cubing the error triples its logarithm instead. An error of $10^{-2}$ becomes $10^{-6}$ and then $10^{-18}$ in that idealized model.

[[simulation convergence-comparison]]

These are model sequences. On a real symmetric problem, cubic convergence requires a good starting vector near a simple eigenpair. A Rayleigh step also involves solving a new shifted system. How would you compare the three methods if your budget were measured in seconds?

---

## Part II: Fancy Methods (all eigenvalues at once)

### QR Algorithm

The industry workhorse — the method behind `numpy.linalg.eig`.

$$A_k = Q_k R_k, \qquad A_{k+1} = R_k Q_k$$

For a real matrix, $Q_k^T A_k Q_k=R_kQ_k$ because $Q_k^T Q_k=I$. Each step therefore preserves the eigenvalues and their sum, the **trace**.

Press **Step** once. The starting diagonal sums to $4+3+2=9$. Check the new sum, allowing for rounding. After several steps, the two entries below the first diagonal entry shrink toward zero and the top left entry approaches 6.14. Why does the lower block keep changing?

[[simulation qr-algorithm-animation]]

The other two eigenvalues form a complex conjugate pair. A real diagonal matrix could never display them. Instead, read the pair from the characteristic polynomial of the lower two-by-two block. The short code below only returns eigenvalues when the matrix reaches triangular form. Try it on a symmetric positive definite matrix with distinct eigenvalues.

```python
def qr_algorithm(A, max_iter=1000, tol=1e-12):
    """
    Factorize, reverse-multiply, repeat until eigenvalues appear on the diagonal.
    """
    A_k = A.copy()
    for i in range(max_iter):
        Q, R = np.linalg.qr(A_k)
        A_k = R @ Q
        off_diag = np.sum(np.abs(np.tril(A_k, -1)))
        if off_diag < tol:
            return np.diag(A_k), A_k, i + 1
    raise RuntimeError("QR did not reach triangular form")
```

**Practical speedups:** Hessenberg reduction first, Wilkinson shifts, implicit QR.

---

### Functions of Matrices

For non-defective $A = T\Lambda T^{-1}$:

$$f(A) = T f(\Lambda) T^{-1}$$

*To apply a function to a matrix, diagonalize it, apply the function to each eigenvalue separately, and transform back. Want $e^A$? Compute $e^{\lambda_i}$ for each eigenvalue.*

The matrix exponential $e^{At}$ solves $\frac{dx}{dt} = Ax$ — connecting eigenvalues directly to dynamical systems and [initial value problems](./initial-value-problems).

[[simulation matrix-exponential]]

---

> **Challenge.** Make a random 4x4 matrix, compute its Gershgorin circles (center = diagonal entry, radius = sum of absolute off-diagonal entries in that row), and plot them. Then plot the actual eigenvalues as dots. Are they all inside the circles? (They must be!)

[[simulation gershgorin-circles]]

## Questions

1. Describe a simple modification of the power method that finds the eigenvalue *closest to a given target* $\sigma$.
2. A matrix has $\lambda_1 = 3$ and $\lambda_2 = -3$. What happens when you run the power method, and why?
3. Show that $A_{k+1} = R_k Q_k$ is similar to $A_k$ (same eigenvalues).

## Challenge

Construct a symmetric $5 \times 5$ matrix $A = Q \Lambda Q^T$ with $\Lambda = \text{diag}(1, 2, 5, 10, 50)$ and $Q$ a random orthogonal matrix. Run power iteration, inverse iteration (targeting $\lambda \approx 5$), and Rayleigh quotient iteration. Track $|\lambda_k - \lambda^*|$ at each step and plot all three on a log scale. How many steps does each need to reach machine precision?
