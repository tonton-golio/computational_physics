# Finite Element Method

## Approximating a field on a mesh

Divide a glacier valley into elements, approximate displacement with local basis functions and enforce the equations in weak form.

## The Approximation

Write the unknown as a weighted sum of basis functions:
$$
u^N(x) = \sum_{i=1}^N a_i \, \phi_i(x)
$$

Each $\phi_i$ is typically a polynomial, nonzero only near node $i$. The coefficients $a_i$ are what we solve for. Substituting into the governing equation $\mathcal{L}(u) = f$ produces a **residual**:
$$
r^N(x) = \mathcal{L}(u^N) - f
$$

For the exact solution, $r = 0$ everywhere. We need a principled way to make it small.

## Galerkin's Method

Require the residual to be **orthogonal** to every basis function:
$$
\int_\Omega r^N(x) \, \phi_i(x) \, dx = 0, \qquad i = 1, \ldots, N
$$

Each basis function tests one independent direction in the approximation space. With piecewise linear functions, derivatives can jump at nodes. Use the [weak form](./weakstokes) to transfer one derivative onto the test function before assembling the equations.

For a symmetric, positive definite stiffness matrix, the resulting Galerkin solution minimizes the error in the energy norm. Other equations can require different stability arguments.

## What Makes It "Finite Element"

Galerkin works with any basis. FEM makes three specific choices:

1. **Mesh the domain** into elements -- intervals in 1D, triangles in 2D, tetrahedra in 3D.
2. **Use local basis functions** -- each $\phi_i$ is a polynomial nonzero only on elements touching node $i$. This is the "finite" in finite element.
3. **Assemble** -- global integrals become sums over elements, producing a **sparse** system $\mathbf{K}\mathbf{a} = \mathbf{f}$.

Sparsity is what makes FEM scale. Each node couples only to its neighbors, so millions of unknowns remain tractable.

## The Variational Perspective

For elastic problems, the true displacement minimizes **potential energy**:
$$
W(u) = \frac{1}{2}\int_\Omega \varepsilon : \sigma \, dV - \int_\Omega \mathbf{f} \cdot u \, dV
$$

The Galerkin equations are exactly the optimality conditions. Nature chooses the energy-minimizing configuration; FEM finds the best approximation within the element space.

## Why do the nodes look exact?

Take a unit bar fixed at $x=0$ and free at $x=1$. Choose units so that the axial stiffness and distributed load are both one. The equation $-u''=1$ with $u(0)=0$ and $u'(1)=0$ gives $u=x-x^2/2$.

A linear element of length $h$ has two basis functions with slopes $-1/h$ and $1/h$. Integrating products of slopes gives the stiffness matrix. Each basis function covers a triangle of area $h/2$, so the load splits equally,

$$
K_e=\frac1h\begin{pmatrix}1&-1\\-1&1\end{pmatrix},
\qquad f_e=\frac h2\begin{pmatrix}1\\1\end{pmatrix}.
$$

Set **Elements** to 1. The only unknown is the right endpoint, so the entire system reduces to $1\cdot u(1)=1/2$. The tip lands exactly on the parabola. Halfway along the bar the straight line predicts $1/4$, while the exact displacement is $3/8$.

[[simulation fem-1d-bar-sim]]

Try 2 and 4 elements. Why do the dots stay on the curve? On a uniform mesh, adding the two contributions at an interior node gives

$$
2u_i-u_{i-1}-u_{i+1}=h^2.
$$

Substitute the exact parabola at the nodes. It satisfies every row, including the free end where $u_N-u_{N-1}=h^2/2$. A test that checks only the nodes would miss all the error.

## Measure between nodes

At distance $s$ from an element's left end the gap between the parabola and its chord is $s(h-s)/2$. The largest gap is $h^2/8$. The root mean square error over the unit bar also scales as $h^2$.

Increase **Max elements** below. Each doubling should cut the error by a factor of four. The horizontal axis counts elements, so the slope on the log-log plot is $-2$ even though the rate in powers of $h$ is positive.

[[simulation fem-convergence]]

## Key results

* FEM approximates the solution itself (as local basis functions), not the derivatives -- this gives it flexibility with irregular geometries that finite differences can't match.
* Galerkin's method: require the residual to be orthogonal to every basis function. $N$ equations for $N$ unknowns.
* Local basis functions give sparse stiffness matrices because functions with disjoint support do not couple in the local bilinear form.
* An exact match at every node can still hide substantial error between nodes.

## Questions

1. In Galerkin, we require $\int r^N \phi_i \, dx = 0$ for every basis function. Why is orthogonality the right condition?
2. FEM produces a sparse stiffness matrix. Why? Which entries of $\mathbf{K}_{ij}$ are nonzero?

## Challenge

Solve $-u''=1$ again using quadratic elements. With exact integration the true solution belongs to your approximation space, so expect only roundoff error. To measure convergence, change the load to $\pi^2\sin(\pi x)$ and fix both ends at zero. Verify $u=\sin(\pi x)$ and compare the $L^2$ errors for linear and quadratic elements as you halve the mesh spacing. Use enough integration points to measure the error inside each element.
