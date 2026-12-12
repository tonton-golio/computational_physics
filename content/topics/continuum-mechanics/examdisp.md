# Continuum Mechanics in a Glacier

## From buoyancy to ice flow

A calving glacier connects buoyancy, elastic deformation and wave propagation in a single physical system.

* **Buoyancy.** The submerged fraction of floating ice equals the ratio of ice density to water density. Stability also depends on geometry.
* **Stress.** Tensile stress near the surface can open crevasses. Compression at depth tends to close them.
* **Elastic waves.** Compression and shear disturbances propagate at different speeds.
* **Viscous flow.** Over longer times, ice creeps. A power-law rheology relates strain rate to deviatoric stress.
* **Discretization.** A finite-element mesh resolves the valley walls. The weak form gives a sparse system for velocity and pressure.

[[simulation unified-map]]

[[simulation glacier-cross-section]]

## Key results

* One equation -- $\rho\,D\mathbf{v}/Dt = \mathbf{f} + \nabla\cdot\sigma$ -- expresses local momentum balance.
* Galerkin projection of the weak form yields a discrete system on the mesh.

Changing the constitutive law for $\sigma$ changes the material response while preserving momentum balance.

## Questions

1. Cauchy's equation is the same for elastic solids and viscous fluids. Write down both constitutive relations. What is the fundamental physical difference?
2. A tsunami travels at ~200 m/s in the open Pacific and slows to ~10 m/s near shore (depth 10 m). By what factor does amplitude increase, assuming energy flux is conserved?
3. The weak form requires less smoothness from the solution than the strong form. Give a concrete physical situation where the true solution has a kink -- and explain why weak form is the right framework.

## Challenge

Model a glacier in a parabolic valley: $y=H(x/W)^2$ for $-W \leq x \leq W$, with $W = 500$ m and surface elevation and maximum depth $H=60$ m. Ice obeys Glen's flow law (power-law rheology with $n = 3$, $K \approx 2 \times 10^{-24}$ Pa$^{-3}$ s$^{-1}$) under the driving stress of a surface slope of $\theta = 3$°. Formulate the 2D Stokes problem in weak form, identify the appropriate boundary conditions (no-slip at the bedrock, stress-free at the surface), and outline the FEniCS implementation. Without computing, predict qualitatively how the velocity profile across the valley will differ from a Newtonian Poiseuille flow -- then explain why that difference matters for predicting how fast icebergs calve from the glacier's terminus.
