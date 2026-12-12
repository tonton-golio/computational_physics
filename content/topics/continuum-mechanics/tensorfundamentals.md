# Tensor Fundamentals

## Directional strain

Stretch a sheet in one direction and compress it in another. A strain tensor describes how the extension depends on direction.

## The Cauchy stress tensor

Consider a small cube inside a loaded material. The traction on each face depends on the face normal.

The Cauchy stress tensor $\sigma$ captures all of this. In 3D, it's a $3 \times 3$ matrix:
$$
\sigma = \begin{pmatrix}
\sigma_{11} & \sigma_{12} & \sigma_{13}\\
\sigma_{21} & \sigma_{22} & \sigma_{23}\\
\sigma_{31} & \sigma_{32} & \sigma_{33}\\
\end{pmatrix}
$$

* **Diagonal elements** ($\sigma_{11}$, $\sigma_{22}$, $\sigma_{33}$): **normal stresses** -- pushing or pulling straight into each face. Positive = tension, negative = compression.
* **Off-diagonal elements** ($\sigma_{12}$, etc.): **shear stresses** -- sliding the faces sideways, like rubbing your hands together.

The columns are **traction vectors**: force per unit area on each face. Units: Pascal ($\text{N/m}^2$).

In the absence of body couples, angular momentum balance implies $\sigma = \sigma^T$. Six independent components remain in three dimensions.

Focus on the right face of the cube. Its outward normal is $\mathbf e_x$, so the force per unit area is $\mathbf t=\sigma\mathbf e_x$. Multiplication by $\mathbf e_x$ picks out the first column. Which arrow pulls straight out of the face? Which two would slide it sideways?

[[simulation stress-tensor-diagram]]

Now imagine cutting the cube along a diagonal with unit normal $(\mathbf e_x+\mathbf e_y)/\sqrt{2}$. The traction on the cut is the sum of the first two columns divided by $\sqrt{2}$. You can predict the force on a face you never measured.

In 2D and 1D, the tensor shrinks:
$$
\sigma_{2D} = \begin{pmatrix}
\sigma_{11} & \sigma_{12}\\
\sigma_{21} & \sigma_{22}\\
\end{pmatrix}, \qquad
\sigma_{1D} = \sigma_{11}
$$

**Normal and shear stresses depend on which plane you cut.** If the normal is an eigenvector of the symmetric stress tensor, the traction is parallel to it and the shear vanishes. The three eigenvalues are the **principal stresses**.

## The Stress Deviator

With tensile stress positive, a hydrostatic pressure $p$ contributes $-pI$ to the stress.

The **stress deviator** strips away the uniform pressure:
$$
s = \sigma + p\,\mathbf{I} \qquad \text{where} \qquad p = -\frac{1}{3}\text{tr}(\sigma)
$$

Written out:
$$
\begin{pmatrix}
s_{11} & s_{12} & s_{13}\\
s_{21} & s_{22} & s_{23}\\
s_{31} & s_{32} & s_{33}\\
\end{pmatrix}
=
\begin{pmatrix}
\sigma_{11} + p & \sigma_{12} & \sigma_{13}\\
\sigma_{21} & \sigma_{22} + p & \sigma_{23}\\
\sigma_{31} & \sigma_{32} & \sigma_{33} + p\\
\end{pmatrix}
$$

In isotropic linear elasticity, hydrostatic stress changes volume while deviatoric stress changes shape.

## Invariants

The stress tensor looks different in different coordinate systems, but certain quantities stay the same no matter how you rotate. These **invariants** are the truly physical quantities.

For the Cauchy stress tensor:

$I_1 = \sigma_1 + \sigma_2 + \sigma_3$

$I_2 = \sigma_1\sigma_2 + \sigma_2\sigma_3 + \sigma_3\sigma_1$

$I_3 = \sigma_1\sigma_2\sigma_3$

For the stress deviator:

$J_1 = s_{kk} = 0$ (by construction -- we removed the pressure)

$J_2 = \frac{1}{2}\text{tr}(s^2) = \frac{1}{2}\left(\text{tr}(\sigma^2) - \frac{1}{3}\text{tr}(\sigma)^2\right)$

$J_3 = \det(s) = \frac{1}{3}\left(\text{tr}(\sigma^3) - \text{tr}(\sigma^2)\text{tr}(\sigma) + \frac{2}{9}\text{tr}(\sigma)^3\right)$

For isotropic von Mises yielding, the shear yield stress divided by the uniaxial yield stress is
$$
\frac{\sigma_{\text{shear,yield}}}{\sigma_{\text{tensile,yield}}} = \frac{1}{\sqrt{3}} \approx 0.577
$$

When this holds, permanent deformation begins when:
$$
\sigma_{\text{von Mises}} = \sqrt{3 J_2}
$$
exceeds the yield strength. Works regardless of your coordinates -- that's the power of invariants.

## Strain rate

Consider a velocity field:
$$
\mathbf{v}(x,y,z) = \begin{pmatrix} v_x(x,y,z)\\ v_y(x,y,z)\\ v_z(x,y,z) \end{pmatrix}
$$

The symmetric part of the velocity gradient is the **strain-rate tensor**.
$$
\dot\varepsilon = \begin{pmatrix}
\frac{\partial v_x}{\partial x} & \frac{1}{2}\left(\frac{\partial v_x}{\partial y}+\frac{\partial v_y}{\partial x}\right) & \frac{1}{2}\left(\frac{\partial v_x}{\partial z}+\frac{\partial v_z}{\partial x}\right)\\
\frac{1}{2}\left(\frac{\partial v_x}{\partial y}+\frac{\partial v_y}{\partial x}\right) & \frac{\partial v_y}{\partial y} & \frac{1}{2}\left(\frac{\partial v_y}{\partial z}+\frac{\partial v_z}{\partial y}\right)\\
\frac{1}{2}\left(\frac{\partial v_x}{\partial z}+\frac{\partial v_z}{\partial x}\right) & \frac{1}{2}\left(\frac{\partial v_y}{\partial z}+\frac{\partial v_z}{\partial y}\right) & \frac{\partial v_z}{\partial z}
\end{pmatrix}
$$

Diagonal entries give extension rates. Off-diagonal entries give half the corresponding engineering shear rates. All entries have units $\mathrm{s}^{-1}$. The eigenvalues are principal strain rates.

## The Velocity Gradient and Spin Tensor

The full velocity gradient also includes rotation.
$$
\nabla\mathbf{v} = \begin{pmatrix}
\frac{\partial v_x}{\partial x} & \frac{\partial v_x}{\partial y} & \frac{\partial v_x}{\partial z}\\
\frac{\partial v_y}{\partial x} & \frac{\partial v_y}{\partial y} & \frac{\partial v_y}{\partial z}\\
\frac{\partial v_z}{\partial x} & \frac{\partial v_z}{\partial y} & \frac{\partial v_z}{\partial z}
\end{pmatrix}
$$

Split this Jacobian into its symmetric and antisymmetric parts.
$$
\nabla\mathbf{v} = \underbrace{\frac{1}{2}\left(\nabla\mathbf{v} + \nabla\mathbf{v}^T\right)}_{\dot\varepsilon \text{ (strain rate)}} + \underbrace{\frac{1}{2}\left(\nabla\mathbf{v} - \nabla\mathbf{v}^T\right)}_{\omega \text{ (spin)}}
$$

For symmetric stress, $\sigma:\nabla\mathbf v=\sigma:\dot\varepsilon$. The antisymmetric spin makes no contribution to stress power.

## Key results

* A tensor is a machine that converts one vector (a surface normal) into another (the force on that surface) -- and it works correctly in any coordinate system.
* The stress tensor has only six independent components because angular momentum conservation forces symmetry.
* The stress deviator isolates what actually changes shape; invariants like $J_2$ let you predict failure regardless of your coordinates.
* The velocity gradient splits into strain rate and spin.

## Questions

1. Why must the stress tensor be symmetric? What physical catastrophe would occur if $\sigma_{12} \neq \sigma_{21}$?
2. You rotate your coordinate system by 45 degrees. The stress tensor entries all change. Yet the von Mises stress $\sqrt{3J_2}$ stays the same. Why?
3. The spin tensor $\omega$ is antisymmetric. What physical quantity does it represent, and why does it carry no energy?

## Challenge

For a 2D velocity field $v_x = Ay$, $v_y = 0$ (simple shear at rate $A$), compute the strain-rate tensor $\dot\varepsilon$ and the spin tensor $\omega$. Find the principal strain rates and the angle of the principal axes. Now imagine you double the shear rate. How do the principal strain rates change, and how does the principal axis orientation change? What does this tell you about the relationship between shear rate and the direction of maximum extension?
