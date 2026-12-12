# Fluids in Motion

Water speeds up in the narrow section of a pipe, even when the flow is steady. If the speed at each point stays the same all day, what accelerates a parcel as it travels through the pipe?

## Ideal Flows

Consider inviscid flow at constant density $\rho$, with gravity as the only body force. We'll allow the fluid to rotate locally.

For an ideal fluid, the only stress is pressure: $\sigma = -p\,\mathbf{I}$. Plug into Cauchy's equation with incompressibility ($\nabla \cdot \mathbf{v} = 0$) and you get the **Euler equations**:
$$
\nabla \cdot \mathbf{v} = 0, \qquad \frac{D\mathbf{v}}{Dt} = \mathbf{g} - \frac{\nabla p}{\rho}
$$

Four equations, four unknowns ($v_x$, $v_y$, $v_z$, $p$). The system is closed.

In this incompressible model pressure adjusts across the whole flow to keep $\nabla\cdot\mathbf v=0$. In a real fluid, pressure disturbances travel at a finite speed.

## Bernoulli's Theorem

In a horizontal constriction the pressure upstream exceeds the pressure ahead of the parcel. The resulting force speeds it up. **Bernoulli's theorem** lets us calculate the pressure drop from the speed change.

The **Bernoulli function**:
$$
H = \frac{1}{2}v^2 + \phi + \frac{p}{\rho}
$$

where $\phi$ is the gravitational potential. Along a streamline in steady flow:
$$
\frac{DH}{Dt} = 0
$$

$H$ is constant along a flowline: kinetic energy + potential energy + pressure energy = constant. Divide by $g$ and you get what engineers call the **total head** -- a quantity in meters you can literally measure as a height.

The gradient of $H$ connects to vorticity:
$$
\nabla H = \mathbf{v} \times (\nabla \times \mathbf{v}) - \frac{\partial \mathbf{v}}{\partial t}
$$

In steady, irrotational flow, $\nabla H = 0$ everywhere -- $H$ is constant not just along streamlines but throughout the entire flow. That's the strongest Bernoulli.

### Predict the pressure at the throat

A sealed pipe carries the same volume per second through every section. In a one-dimensional model that means $Av$ is constant. Set the **Constriction ratio** to 0.50 and **Inlet velocity** to 2 m/s. Halving the area doubles the speed to 4 m/s. For water with $\rho=1000$ kg/m³, Bernoulli gives

$$
p_\mathrm{in}-p_\mathrm{min}
=\frac{\rho}{2}(4^2-2^2)=6000\,\mathrm{Pa}.
$$

Look for a 6 kPa dip at the throat. Double the inlet speed. Will the dip double or quadruple?

[[simulation bernoulli-streamline]]

Pressure recovers downstream in this lossless model. [Viscous flow](./viscousflow) dissipates mechanical energy, so a real pipe can have a net pressure drop even when the inlet and outlet areas agree.

## Vorticity

Imagine a tiny paddle wheel drifting with the water. A velocity gradient across it can make it spin. The **vorticity** is twice the local angular velocity of a fluid element,

$$
\boldsymbol{\omega} = \nabla \times \mathbf{v}.
$$

If vorticity is zero everywhere, the flow is **irrotational** and things simplify enormously. If nonzero, the flow has internal structure -- swirling eddies behind rocks.

Taking the curl of Euler's equation gives the **vorticity equation**:
$$
\frac{\partial \boldsymbol{\omega}}{\partial t} = \nabla \times (\mathbf{v} \times \boldsymbol{\omega})
$$

If $\boldsymbol{\omega}=0$ everywhere, the right side vanishes. A smooth flow that starts irrotational stays irrotational under our assumptions.

## Circulation and Stokes' Theorem

The **circulation** $\Gamma$ around a closed curve:
$$
\Gamma = \oint_C \mathbf{v} \cdot d\mathbf{l} = \int_S \boldsymbol{\omega} \cdot d\mathbf{S}
$$

Circulation is the "total spin" enclosed by a loop. Kelvin's theorem says that for an ideal fluid, circulation around a material loop is conserved. Vorticity isn't created or destroyed -- just transported and stretched.

## Key results

* Along one streamline in steady, inviscid flow of constant density, faster flow at the same elevation means lower pressure.
* Vorticity $\omega = \nabla \times \mathbf{v}$ measures local spin; Kelvin's theorem says it can't spontaneously appear in an ideal fluid.
* Pressure in an incompressible fluid is non-local: it adjusts everywhere instantly.

## Questions

1. Water flows steadily through a horizontal, lossless pipe that narrows from diameter 4 cm to 2 cm. If the velocity in the wide section is 1 m/s, what is the velocity in the narrow section? What is the pressure difference? (Use Bernoulli and $\rho = 1000$ kg/m^3.)
2. Bernoulli's function $H = \frac{1}{2}v^2 + gz + p/\rho$ is constant along a streamline in steady flow. Under what stronger condition is it constant throughout the entire flow field?

## Challenge

A wing profile creates faster flow over the top surface than the bottom. Model the wing as a 2D flat plate of chord length $c$ in a uniform flow of speed $U_\infty$. Using Bernoulli's theorem, if the top-surface velocity is $U_\infty + \Delta v$ and the bottom-surface velocity is $U_\infty - \Delta v$ (for small $\Delta v \ll U_\infty$), derive the lift force per unit span. Express the answer in terms of $\rho$, $U_\infty$, $c$, and $\Delta v/U_\infty$. Now consider: Kelvin's theorem says total circulation is conserved. If the wing generates positive circulation, where must an equal and opposite circulation appear?
