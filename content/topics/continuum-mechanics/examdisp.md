# Continuum Mechanics in a Glacier

A glacier can transmit a sharp elastic pulse when ice cracks and still flow downhill over years. How can the same material behave like a solid and a fluid?

Follow the two paths from momentum balance on the map. For a brief disturbance, relate stress to strain and you get elastic waves. Over long times, relate stress to strain *rate* and neglect inertia. Now you have a creeping flow.

[[simulation unified-map]]

## How fast does the surface move?

Start with a uniform slab of thickness $H$ on a slope of angle $\theta$. Measure $y$ up from the bed, perpendicular to the slope. The shear stress at any height supports the downhill weight per unit area of the ice above it,

$$
\tau(y)=\rho g(H-y)\sin\theta.
$$

The surface is stress-free. The bed bears the largest stress. Glen's law relates the velocity gradient to this stress through $du/dy=C\tau^n$. If the ice sticks to the bed, integrate from $u(0)=0$ to find the surface speed,

$$
u(H)=\frac{C(\rho g\sin\theta)^n}{n+1}H^{n+1}.
$$

Set **Slope angle** to 5° and **Glen exponent** to 3. Increase **Ice thickness** from 100 to 200 m. The stress at the bed doubles. The velocity gradient there increases eightfold, and there's twice as much ice to integrate through. Look for a sixteenfold increase in surface speed.

[[simulation glacier-cross-section]]

Now set the exponent to 1. The two velocity curves coincide. Why doesn't the stress curve move? Gravity sets the stress in this slab, while the material law tells you how fast the ice deforms under that stress.

## From the slab to the valley

A valley has walls that also carry shear. The stress now depends on position across the valley as well as depth. A [finite element mesh](./fem) lets you fit the rock boundary, prescribe zero velocity there and impose zero traction on the free surface. The slab gives you a useful check near the middle of a very wide valley.

## Key results

* One equation -- $\rho\,D\mathbf{v}/Dt = \mathbf{f} + \nabla\cdot\sigma$ -- expresses local momentum balance.
* Galerkin projection of the weak form yields a discrete system on the mesh.

Changing the constitutive law for $\sigma$ changes the material response while preserving momentum balance.

## Questions

1. Cauchy's equation is the same for elastic solids and viscous fluids. Write down both constitutive relations. What is the fundamental physical difference?
2. If the ice slides at a constant speed along the bed, which step of the slab calculation changes? How could you tell sliding from internal deformation using measurements at several depths?
3. The weak form requires less smoothness from the solution than the strong form. Give a concrete physical situation where the true solution has a kink -- and explain why weak form is the right framework.

## Challenge

Model a glacier in a parabolic valley with bed $y=H(x/W)^2$ for $-W \leq x \leq W$. Take $W = 500$ m and a flat cross-sectional surface at $H=60$ m. Ice obeys Glen's flow law with $n=3$ under the driving stress of a surface slope of $\theta = 3$°. Formulate the 2D Stokes problem in weak form, identify the appropriate boundary conditions (no-slip at the bedrock, stress-free at the surface), and outline the FEniCS implementation. Predict where shear will be strongest, then compare the velocity at the centerline with the slab prediction. How would you check whether your result changes when you refine the mesh near the walls?
