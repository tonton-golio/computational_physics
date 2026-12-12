# Weak Stokes Formulation

## Testing the momentum balance

Multiply the momentum equation by a test function and integrate by parts. The weak form requires only first derivatives of velocity.

## The Weak Form

Start with steady Stokes flow:
$$
-\nabla\cdot(2\eta\dot{\varepsilon}(\mathbf v))+\nabla p=\mathbf f,\qquad \nabla\cdot\mathbf v=0.
$$

Multiply by a test function $\mathbf{w}$ (vanishes on Dirichlet boundaries), integrate over $\Omega$, and integrate by parts:
$$
\int_\Omega 2\eta\,\dot{\varepsilon}(\mathbf{v}) : \dot{\varepsilon}(\mathbf{w}) \, dV - \int_\Omega p \, (\nabla \cdot \mathbf{w}) \, dV = \int_\Omega \mathbf{f} \cdot \mathbf{w} \, dV + \int_{\Gamma_N} \mathbf{t} \cdot \mathbf{w} \, dS
$$

The incompressibility constraint tested against scalar $q$:
$$
\int_\Omega q \, (\nabla \cdot \mathbf{v}) \, dV = 0
$$

The weak form requires square-integrable first derivatives of velocity and test functions. Continuous piecewise polynomials meet this requirement even when their gradients jump across element boundaries.

## From Weak Form to Linear System

In FEM, we approximate $\mathbf{v}$ and $p$ as combinations of basis functions. The weak form becomes:
$$
\begin{pmatrix} \mathbf{K} & \mathbf{G}^T \\ \mathbf{G} & \mathbf{0} \end{pmatrix} \begin{pmatrix} \mathbf{u} \\ \mathbf{p} \end{pmatrix} = \begin{pmatrix} \mathbf{f} \\ \mathbf{0} \end{pmatrix}
$$

This is a **saddle-point system**: $\mathbf{K}$ handles viscosity, $\mathbf{G}$ enforces incompressibility, and the zero block means pressure has no self-coupling -- it's determined entirely through its interaction with velocity.

For an unstabilized mixed method, the discrete inf-sup condition controls spurious pressure modes. A common choice uses quadratic velocity and linear pressure on suitable triangular meshes.

### A pressure test for your solver

Suppose you prescribe the velocity on the entire boundary. Add a constant $c$ to every pressure. In the strong form the gradient stays the same. In the weak form the extra term vanishes too,

$$
-c\int_\Omega\nabla\cdot\mathbf w\,dV
=-c\int_{\partial\Omega}\mathbf w\cdot\mathbf n\,dS=0,
$$

because $\mathbf w$ vanishes there. The discrete system inherits this ambiguity. You can fix the mean pressure to zero. If pressure still oscillates between neighboring elements, check whether your discrete spaces admit extra pressure patterns that the velocity tests can't detect.

## Key results

* A sufficiently regular weak solution satisfies the strong equations.
* Integration by parts moves one derivative onto the test function and exposes the boundary traction.
* Stability depends on the pairing of velocity and pressure spaces.

## Questions

1. What does it mean for a test function to "vanish on the boundary where velocities are prescribed"? What would go wrong if test functions were nonzero on Dirichlet boundaries?
2. The weak form has first derivatives of both $\mathbf{v}$ and $\mathbf{w}$, while the strong form has second derivatives of $\mathbf{v}$ alone. Why is first-differentiability easier to achieve in a finite element approximation?

## Challenge

Derive the weak form of the one-dimensional Poisson equation with homogeneous Dirichlet conditions. Assemble the stiffness matrix for linear hat functions on a uniform mesh.
