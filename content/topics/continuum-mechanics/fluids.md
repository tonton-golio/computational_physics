# Fluids at Rest

## Shear and pressure

Under constant shear stress a Newtonian fluid keeps deforming. An elastic solid can sustain the same stress at fixed strain.

A **fluid** is a material with zero shear modulus. At rest, the only stress it sustains is pressure -- equal in all directions:
$$
\sigma_{ij} = -p \, \delta_{ij}
$$

Positive pressure gives a negative normal stress because we count tension as positive. Every face of a tiny cube feels the same inward push per unit area.

## Pressure

The force on a small surface element $d\mathbf{S}$ due to pressure:
$$
d\mathbf{F} = -p \, d\mathbf{S}
$$

The minus sign: the fluid pushes *inward*, trying to expand. In a gravitational field, pressure increases with depth. You feel this in a swimming pool -- ears popping as you dive.

Static equilibrium:
$$
\nabla p = \rho \, \mathbf{g}
$$

This is the **hydrostatic equation**. For constant-density fluid with gravity pointing down:
$$
p(z) = p_0 + \rho g (z_0 - z)
$$

Every 10 meters of water adds about 1 atmosphere of pressure.

## Equation of State

For an ideal gas: $p = \rho R T / M_{\text{mol}}$. For liquids, the **bulk modulus** $K = -V \, dp/dV$ tells you how much pressure changes when you compress the fluid. Water: $K \approx 2.2$ GPa, which is why it's nearly incompressible under everyday conditions.

## Buoyancy

Imagine replacing the underwater part of a boat with water. The surrounding pressure would support that water exactly. Put the boat back and the surrounding water pushes just as hard on the same submerged surface.

Let $V_\mathrm{sub}$ be the submerged volume in a fluid of uniform density $\rho_f$. Neglecting air buoyancy, the upward force is $\rho_f g V_\mathrm{sub}$. A boat of mass $m$ floats in equilibrium when that equals its weight,

$$
\rho_f V_\mathrm{sub}=m.
$$

For a uniform rectangular block of height $H$ and density $\rho_b$, the cross-sectional area cancels. Its draft $d$ satisfies $d/H=\rho_b/\rho_f$. Does making the block wider make it float higher?

## Stability

Floating isn't enough. A floating body must be *stable* -- nudge it, and it rocks back upright rather than capsizing.

Gravity pulls down through the **center of gravity** $G$. Buoyancy pushes up through the **center of buoyancy** $B$, the centroid of the displaced water. Tilt the block and the lower side displaces more water. The upward force shifts toward that side.

For a small tilt, the new buoyancy line meets the original centerline of the block at the **metacentre** $M$. If $M$ is above $G$, buoyancy tends to roll the block upright again. For a uniform rectangular block of width $W$, their signed separation is

$$
GM=\frac{d}{2}+\frac{W^2}{12d}-\frac{H}{2}.
$$

The first and last terms locate $B$ and $G$ above the base. The middle term measures how far the buoyancy line shifts per radian of tilt. It grows quickly with width because the outer edges both sweep through more water and act farther from the center.

At **Density ratio** 0.60, the 2 m tall block has a draft of 1.20 m. Increase **Body width** from 2 to 3 m. Watch the sign of $GM$ as you go. The draft stays fixed even as the stability changes.

[[simulation archimedes-stability]]

## Key results

* A fluid can't resist shear. At rest, the only allowed stress is isotropic pressure.
* The hydrostatic equation $\nabla p = \rho\mathbf{g}$ is Cauchy's equation with all velocities set to zero.
* Archimedes' principle: a floating body displaces its own weight of fluid. You don't need to know the shape -- just the mass and the fluid's density.
* For a floating body, positive metacentric height gives a restoring moment for small tilts.

## Questions

1. A submarine descends from the surface to 300 m depth in seawater ($\rho \approx 1025$ kg/m^3). By how much does the external pressure on the hull increase?
2. A hollow steel sphere has outer radius 10 cm and wall thickness 2 mm ($\rho_{\text{steel}} \approx 7800$ kg/m^3). Does it float in water? Show your calculation.

## Challenge

Derive the width term in $GM$. Tilt a rectangular barge of length $L$ through a small angle $\theta$. At transverse position $x$ the change in submerged depth is approximately $x\theta$. Integrate the first moment $x(x\theta)L\,dx$ across the width, then divide by the displaced volume to find the shift of $B$. What changes if you raise the cargo without changing the total mass?
