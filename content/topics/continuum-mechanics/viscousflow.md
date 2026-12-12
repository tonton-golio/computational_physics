# Viscous Flow

## Inertia and viscosity

The Reynolds number compares inertia with viscosity and helps predict how a change of speed alters the flow.

## Viscosity

Viscosity is a fluid's resistance to being sheared. Imagine two parallel plates with fluid between them. Slide the top plate while holding the bottom still. The fluid develops a velocity gradient. **Newton's law of viscosity**:
$$
\sigma_{xy} = \eta \frac{dv_x}{dy}
$$

Shear stress proportional to velocity gradient. The constant $\eta$ is **dynamic viscosity** (Pa$\cdot$s). Water: $\eta \approx 10^{-3}$ Pa$\cdot$s. Honey: $\eta \approx 2$--$10$ Pa$\cdot$s.

The **kinematic viscosity** $\nu = \eta/\rho$ is what shows up in the equations. Water: $\nu \approx 10^{-6}$ m$^2$/s. Air: $\nu \approx 1.5 \times 10^{-5}$ m$^2$/s.

## Viscosity as Diffusion

After a plate starts moving, the velocity profile evolves as follows.
$$
\frac{\partial v_x}{\partial t} = \nu \frac{\partial^2 v_x}{\partial y^2}
$$

Viscosity diffuses momentum. After a sudden change in wall speed, the thickness of the affected layer scales as $\sqrt{\nu t}$.

## The Viscous Stress Tensor

For a general incompressible Newtonian fluid:
$$
\sigma = -p\,\mathbf{I} + 2\eta\,\dot{\varepsilon}
$$

Compare to the elastic solid: $\sigma = -p\,\mathbf{I} + 2\mu\,\varepsilon$. Identical *structure*. The difference: fluids resist the *rate* of deformation, solids resist deformation itself.

## The Navier-Stokes Equation

Plug the viscous stress into Cauchy's equation for an incompressible, Newtonian fluid:
$$
\frac{\partial \mathbf{v}}{\partial t} + (\mathbf{v} \cdot \nabla)\mathbf{v} = \mathbf{g} - \frac{1}{\rho_0}\nabla p + \nu \nabla^2 \mathbf{v}, \qquad \nabla \cdot \mathbf{v} = 0
$$

Every term means something:

| Term | What it means |
|------|--------------|
| $\partial \mathbf{v}/\partial t$ | Local acceleration at a fixed point |
| $(\mathbf{v} \cdot \nabla)\mathbf{v}$ | Momentum carried by the flow itself |
| $\mathbf{g}$ | Gravity |
| $-\nabla p / \rho_0$ | Pressure gradient -- flow from high to low |
| $\nu \nabla^2 \mathbf{v}$ | Viscous diffusion -- friction smears velocity |

These equations can produce laminar flow, turbulence, boundary layers, vortex streets, and chaos -- all from four lines of math.

## The Reynolds Number

$$
\text{Re} = \frac{UL}{\nu}
$$

* **Re $\ll$ 1**: Viscosity dominates. Smooth, predictable creeping flow. Bacteria in mucus.
* **Re $\sim$ 1**: A fair fight.
* **Re $\gg$ 1**. Inertia dominates on the scale $L$. A thin region near a wall can still be controlled by viscosity.

| System | Re |
|--------|----|
| Bacterium | $\sim 10^{-4}$ |
| Blood in capillaries | $\sim 10^{-3}$ |
| Honey pouring | $\sim 10^{-1}$ |
| Water in a pipe | $\sim 10^3$ |
| Airplane wing | $\sim 10^7$ |
| Ocean currents | $\sim 10^9$ |

## How far does a wall slow the flow?

A stationary plate brings fluid at its surface to rest. A distance $x$ downstream, momentum has had roughly $x/U$ seconds to diffuse away from the wall. Put that time into our diffusion estimate to get the thickness of the **boundary layer**,

$$
\delta\sim\sqrt{\frac{\nu x}{U}}=\frac{x}{\sqrt{\mathrm{Re}_x}},
\qquad \mathrm{Re}_x=\frac{Ux}{\nu}.
$$

Set $\mathrm{Re}_L$ to 100,000. On the curve for $x/L=1$, find the height where the speed reaches 9 m/s, or 90% of the incoming speed. Raise $\mathrm{Re}_L$ to 400,000. You should need only half the height. Check the axis labels as the plot rescales.

[[simulation boundary-layer]]

The curves assume laminar flow all along the plate. A real boundary layer can become turbulent, which changes how rapidly momentum diffuses across it.

## Newtonian vs. Non-Newtonian

Everything above assumes **Newtonian**: stress linearly proportional to strain rate. Many fluids break this rule.

* **Shear-thinning** ($n < 1$): viscosity *drops* under shear. Ketchup, blood, paint. Shake the bottle -- the shearing makes it flow.
* **Shear-thickening** ($n > 1$): viscosity *rises* under shear. Cornstarch in water (oobleck), wet sand.

The power-law model: $\sigma = K \dot{\gamma}^n$. Navier-Stokes is the special case $n = 1$.

## Key results

* Viscosity is momentum diffusion: it smooths velocity gradients the way thermal conductivity smooths temperature gradients.
* The Reynolds number $\text{Re} = UL/\nu$ is the single most important dimensionless number in fluid mechanics: inertia versus viscosity.
* The boundary-layer thickness grows as $\sqrt{\nu t}$ -- diffusive scaling at its finest.
* Non-Newtonian fluids (ketchup, blood, glacial ice) are far more common in nature than the Newtonian ideal.

## Questions

1. The kinematic viscosity of air ($\nu \approx 1.5 \times 10^{-5}$ m^2/s) is actually *larger* than water's ($\nu \approx 10^{-6}$ m^2/s), even though air is far less "sticky." How is this possible, and what does it mean physically?
2. A bacterium ($L \sim 2\,\mu$m, $U \sim 30\,\mu$m/s) swims in water. Estimate its Reynolds number. What swimming strategy would be useless at this Re?

## Challenge

Consider a one-dimensional unsteady flow where a flat plate is suddenly set in motion at speed $U_0$ at time $t = 0$. The velocity $v_x(y,t)$ satisfies the diffusion equation $\partial v_x/\partial t = \nu\,\partial^2 v_x/\partial y^2$ with $v_x(0,t) = U_0$ and $v_x(\infty,t) = 0$. Use dimensional analysis to argue that the solution must take the form $v_x = U_0\,f(\eta)$ where $\eta = y/\sqrt{\nu t}$. Derive the ODE for $f(\eta)$, identify what boundary conditions it satisfies, and explain physically why the "thickness" of the viscous layer grows as $\sqrt{\nu t}$ rather than linearly in time.
