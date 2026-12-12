# Partial Differential Equations

Heat a metal plate along a thin ring. Can the center warm up while the hottest part cools down? To predict both temperatures, replace the plate with a grid and let each point exchange heat with its neighbors. That turns a time-dependent partial differential equation into a system of [ordinary differential equations](./initial-value-problems).

## Key results

* PDEs come in three flavors — elliptic (equilibrium), parabolic (diffusion), hyperbolic (waves) — and each demands a different numerical strategy.
* For an explicit wave solver, the numerical stencil must reach far enough to include the physical sources of each update.
* For a consistent linear finite difference approximation to a well-posed linear initial-value problem, stability and convergence are equivalent.
* Fourier spectral differentiation can converge exponentially for analytic periodic data.

## Classification

Second-order linear PDEs in two variables: $A u_{xx} + 2B u_{xy} + C u_{yy} + \text{lower order} = 0$.

The discriminant $B^2 - AC$ determines the type:

* **Elliptic** ($B^2 - AC < 0$): Laplace equation $\nabla^2 u = 0$. Things that have settled down.
* **Parabolic** ($B^2 - AC = 0$): Heat equation $u_t = \alpha \nabla^2 u$. Things that are settling down.
* **Hyperbolic** ($B^2 - AC > 0$): Wave equation $u_{tt} = c^2 \nabla^2 u$. Things that are sloshing around.

*Elliptic = rubber sheet draped over a frame. Parabolic = heat spreading until everything's the same temperature. Hyperbolic = waves in a pond.*

Each type needs different numerics and different boundary conditions.

## Finite Difference Methods

Replace continuous derivatives with discrete approximations on a grid:

$$
\frac{\partial u}{\partial x} \approx \frac{u_{i+1} - u_{i-1}}{2\Delta x} \quad (O(\Delta x^2))
$$

$$
\frac{\partial^2 u}{\partial x^2} \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2} \quad (O(\Delta x^2))
$$

*First derivative = slope between neighbors. Second derivative = curvature: how much a point deviates from the average of its neighbors.*

For smooth data, halving $\Delta x$ cuts the leading spatial error by a factor of four. On a fixed interval you need roughly twice as many points. On a square, halving both spacings takes roughly four times as many.

## The Heat Equation

1D heat equation $u_t = \alpha u_{xx}$. The **FTCS scheme** (Forward Time, Central Space):

$$
u_i^{n+1} = u_i^n + r(u_{i+1}^n - 2u_i^n + u_{i-1}^n), \qquad r = \alpha \Delta t / \Delta x^2.
$$

Rewrite this as a weighted average. The center keeps a fraction $1-2r$, and each neighbor contributes $r$. For $0\le r\le1/2$ the weights are nonnegative and sum to one, so the hottest point can't get hotter.

On a square mesh each point has four neighbors. Its own weight is now $1-4r$, giving the stability limit $r\le1/4$. Why does exceeding that limit matter? Imagine a checkerboard of alternating $+1$ and $-1$ errors. All four neighbors have the opposite sign, so one step multiplies each interior error by $1-8r$. Above $1/4$ this factor is less than $-1$. The error flips sign and grows.

Select **Ring** and run the solver. Watch the center fill in while the maximum temperature falls. Heat also leaves through the edges held at zero, so the integrated temperature can fall too. Reset and double the diffusivity. Compare the patterns at equal step counts.

[[simulation heat-equation-2d]]

**Backward Euler** (implicit): unconditionally stable, but requires solving a tridiagonal system each step.

**Crank-Nicolson**: averages explicit and implicit, giving $O(\Delta t^2, \Delta x^2)$ accuracy while remaining unconditionally stable.

## The Wave Equation

For the 1D wave equation $u_{tt}=c^2u_{xx}$, take a centered second difference in time as well as space. With $C=c\Delta t/\Delta x$, solve for the newest value.

$$
u_i^{n+1}=2u_i^n-u_i^{n-1}
+C^2(u_{i+1}^n-2u_i^n+u_{i-1}^n).
$$

The stability limit for this scheme is $C\le1$.

*Information travels at speed $c$. Your time step must be small enough that the scheme can keep up. If the wave moves faster than one grid cell per time step, the scheme misses information and explodes.*

## Elliptic Problems

Laplace's equation $\nabla^2 u = 0$ on a 2D grid gives the five-point stencil:

$$u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4u_{i,j} = 0$$

*At equilibrium, every point equals the average of its four neighbors. If it didn't, heat would flow.*

This produces a large sparse linear system. For a 2D grid with $N$ points per side, that's $N^2$ unknowns and a million-by-million matrix (for $N=1000$). Only tractable because it's sparse. Iterative methods (Jacobi, Gauss-Seidel, SOR) are preferred for large problems.

## Boundary Conditions

* **Dirichlet**: $u = g$ on boundary. Values known, directly substituted.
* **Neumann**: $\partial u/\partial n = g$. Use ghost points outside the domain.
* **Robin**: $\alpha u + \beta \partial u/\partial n = g$. Combines both.

## Spectral Methods

For smooth solutions with periodic boundaries, represent the solution in Fourier modes. Differentiation in physical space becomes multiplication in Fourier space:

$$\frac{\partial u}{\partial x} \longleftrightarrow ik\hat{u}_k$$

*Transform, multiply by $ik$, transform back. The [FFT](./fft) makes this $O(N\log N)$.*

Fourier coefficients of analytic periodic functions decay exponentially. Finite smoothness or jumps can slow convergence. Chebyshev methods are an option on nonperiodic intervals.

## When diffusion competes with reactions

The next simulation uses the same five-point spatial differences as the plate, with periodic edges. Two concentrations, $p$ and $q$, diffuse at different rates. A local reaction adds $p^2q$ to the rate of change of $p$ and subtracts it from that of $q$. A patch rich in $p$ can grow faster while it has enough $q$ to draw on.

Start with **Standard** at resolution 64 and $dt=0.005$. Watch where high values of $p$ coincide with low values of $q$. Then reset and try $dt=0.001$ at the same resolution. Compare at the same simulated time. Each reset adds fresh random perturbations, so individual spots can move. Compare typical feature sizes and contrast.

[[simulation reaction-diffusion]]

## Stability and Convergence

The **Lax equivalence theorem** applies to a consistent linear finite difference scheme for a well-posed linear initial-value problem. Under these assumptions stability is equivalent to convergence.

Nonlinear conservation laws need additional analysis. For example, an entropy condition selects the physical solution after a shock forms.

**Von Neumann analysis**: substitute a Fourier mode $u_j^n = g^n e^{ij\theta}$ and require $|g| \leq 1$ for all wave numbers. The standard tool for CFL-type restrictions.

> **Challenge.** Set $u(x,0)=\sin(\pi x)$ on $[0,1]$ with zero boundary values. Add a small alternating perturbation to the interior grid values. Compare its evolution at $r=0.4$ and $r=0.6$. Why might the instability take longer to appear without the perturbation?

## Summary

| PDE Type | Example | Stable Explicit Scheme | Implicit Alternative |
|----------|---------|----------------------|---------------------|
| Parabolic | 1D heat equation | FTCS ($r \leq 1/2$) | Crank-Nicolson |
| Hyperbolic | 1D wave equation | Leapfrog ($C \leq 1$) | Implicit leapfrog |
| Elliptic | Laplace equation | N/A (no time) | Direct solve or SOR |

---

## Questions

1. The FTCS scheme for the heat equation is conditionally stable with $r \leq 1/2$. If you halve $\Delta x$, what must happen to $\Delta t$, and how does this affect the total number of time steps?
2. The five-point stencil says every interior point equals the average of its neighbors. Use this to argue that the solution's maximum must occur on the boundary.

## Challenge

Implement the 2D heat equation $u_t = \alpha(u_{xx} + u_{yy})$ on the unit square with $u = 0$ on the boundary and $u(x,y,0) = \sin(\pi x)\sin(\pi y)$. The exact solution is $u = e^{-2\pi^2\alpha t}\sin(\pi x)\sin(\pi y)$. Implement both FTCS and Crank-Nicolson. Compare: (a) stability limits, (b) error at $t = 0.1$ vs $\Delta t$.
