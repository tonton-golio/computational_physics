# Channels and Pipes

## Fully developed flow

For laminar Poiseuille flow at fixed pressure drop and pipe length, flow rate scales as the fourth power of radius. A 10% narrower pipe carries about a third less fluid.

For **steady**, **fully developed**, **unidirectional** flow, the nonlinear advection term $(\mathbf{v} \cdot \nabla)\mathbf{v}$ vanishes. Navier-Stokes reduces to a balance between the pressure gradient and viscous friction -- solvable by hand.

## Pressure-Driven Channel Flow

Two infinite parallel plates separated by distance $2a$, fluid pushed through by pressure gradient $G = -dp/dx$. No-slip at the walls, symmetry:
$$
v_x(y) = \frac{G}{2\eta}(a^2 - y^2)
$$

A **parabola**: fastest in the center, zero at the walls. This is **Poiseuille flow** between plates.

The parabola's shape tells you about the fluid. Newtonian ($n = 1$): perfect parabola. **Shear-thinning** ($n < 1$): flatter in the middle, drops sharply near walls. **Shear-thickening** ($n > 1$): sharper peak in the center.

## Gravity-Driven Planar Flow

Tilt the channel. Instead of pressure, gravity drives the flow. Think rain streaming down a tilted roof.

For a film of thickness $a$ on a plane at angle $\theta$:
$$
v_x(y) = \frac{g_0 \sin\theta}{2\nu}(2ay - y^2)
$$

Maximum velocity at the free surface ($y = a$), zero at the wall ($y = 0$).

## Laminar Pipe Flow

Now the star. Steady flow through a circular pipe of radius $a$ driven by pressure gradient $G$:
$$
v_z(r) = \frac{G}{4\eta}(a^2 - r^2)
$$

Parabolic again. The **volume flow rate**:
$$
Q = \frac{\pi G a^4}{8\eta}
$$

This is the **Hagen-Poiseuille law**: flow rate scales with the *fourth power* of the pipe radius. Double the diameter, get 16 times the flow.

At fixed pressure drop a 10% reduction in radius lowers the Poiseuille flow rate by about 34%.

Use the mean speed $U$ and diameter $D$ to check $\mathrm{Re}=UD/\nu$. Near 2300, disturbances can trigger transition to turbulence. The precise onset depends on inlet conditions and how strongly the flow is disturbed.

## What changes the profile?

Consider a cylinder of fluid with radius $r$ and length $\ell$ inside the pipe. Pressure pushes on the ends with net force $G\ell\pi r^2$. Shear on the curved surface resists with force $2\pi r\ell\tau$. Balancing them gives $\tau=Gr/2$.

For a power-law fluid $\tau=K|dv_z/dr|^n$, so the slope's magnitude scales as $r^{1/n}$. Integrate from the no-slip wall to find the normalized profile

$$
\frac{v_z(r)}{v_z(0)}=1-\left(\frac{r}{a}\right)^{1+1/n}.
$$

Set **Power-law index** to 1. The curves for the power-law fluid and the Newtonian fluid coincide. At half the radius the speed is 75% of the center speed. Lower $n$ to 0.5 and predict the new fraction. How does it compare with the curve for ice?

[[simulation poiseuille-vs-power-law]]

## Key results

* For steady, fully developed flow, Navier-Stokes becomes a simple ODE -- solvable by hand.
* Both pressure-driven and gravity-driven flows produce parabolas for Newtonian fluids. The parabola sharpens ($n > 1$) or blunts ($n < 1$) for non-Newtonian materials.
* The fourth-power law assumes a rigid tube, a Newtonian fluid and a fixed pressure gradient. Blood cells and flexible vessel walls can change that prediction.

## Questions

1. A pipe of radius $a$ carries fluid at flow rate $Q$. Replace it with a pipe of radius $2a$ at the same pressure gradient. By what factor does flow rate increase? By what factor does mean velocity change?
2. In gravity-driven planar flow, maximum velocity is at the free surface, not the center. Why? Where would the maximum occur between two no-slip walls?

## Challenge

Blood ($\eta \approx 3 \times 10^{-3}$ Pa$\cdot$s, $\rho \approx 1060$ kg/m^3) flows through a capillary of radius 4 $\mu$m and length 1 mm, driven by a pressure difference of 25 Pa. Compute the volume flow rate using the Hagen-Poiseuille law. Then check the Reynolds number -- is laminar flow a reasonable assumption? Now suppose the capillary narrows to radius 3.5 $\mu$m due to plaque buildup. By what percentage does the flow rate drop at the same pressure difference? What additional pressure would be needed to restore the original flow rate?
