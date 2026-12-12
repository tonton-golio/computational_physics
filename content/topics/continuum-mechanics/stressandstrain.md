# Stress and Strain

## Normal and shear stress

Across a cut through a loaded solid, force per unit area has two parts. **Normal stress** acts perpendicular to the cut and **shear stress** acts along it.

## The Stress Tensor

Imagine slicing through a stressed material with an imaginary plane. Its orientation is described by the outward normal $\hat{n}$. The **traction vector** -- force per unit area on that surface -- is:
$$
t_i = \sigma_{ij} \, n_j
$$

In the absence of body couples, angular momentum balance implies a symmetric stress tensor ($\sigma_{ij} = \sigma_{ji}$) with six independent components in 3D.

[[simulation stress-strain-sim]]

## Principal Stresses

No matter how complicated the stress state, there's always a special orientation where all shear vanishes. In this **principal coordinate system**, the stress tensor is diagonal:
$$
\sigma = \begin{pmatrix} \sigma_1 & 0 & 0 \\ 0 & \sigma_2 & 0 \\ 0 & 0 & \sigma_3 \end{pmatrix}
$$

The values $\sigma_1$, $\sigma_2$, $\sigma_3$ are the **principal stresses** -- the eigenvalues of $\sigma_{ij}$. They tell you the maximum and minimum normal stresses at that point. Finding them is just an eigenvalue problem.

## The Strain Tensor

When you push on a material, it deforms. The **strain tensor** quantifies that:
$$
\varepsilon_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i}\right)
$$

* **Normal strain** ($\varepsilon_{ii}$): fractional change in length along axis $i$. Positive = stretching, negative = compressing.
* **Shear strain** ($\varepsilon_{ij}$, $i \neq j$): change in angle between two originally perpendicular lines. It measures skewing.

## Hooke's Law

Stress causes strain, and strain implies stress. What's the relationship?

For an isotropic linear elastic material, the constitutive law is
$$
\sigma_{ij} = \lambda \, \varepsilon_{kk} \, \delta_{ij} + 2\mu \, \varepsilon_{ij}
$$

Here $\lambda$ and $\mu$ are the **Lame parameters**. Equivalently, using Young's modulus $E$ and Poisson's ratio $\nu$:
$$
\varepsilon_{ij} = \frac{1+\nu}{E}\,\sigma_{ij} - \frac{\nu}{E}\,\sigma_{kk}\,\delta_{ij}
$$

What do the constants mean?

* **Young's modulus** $E$: how stiff? Steel: $\sim 200$ GPa. Rubber: $\sim 0.01$ GPa.
* **Poisson's ratio** $\nu$: when you stretch in one direction, how much does it thin in the others? Most materials: $\nu \approx 0.3$. Incompressible materials like rubber: $\nu \approx 0.5$.

[[simulation stress-strain-curve]]

## Mohr's Circle

You have a stress state. You want to know: if I cut through the material at some angle, what normal and shear stress will I see? You *could* do the matrix rotation every time. Or you could use **Mohr's circle**.

Given principal stresses $\sigma_1 > \sigma_2 > \sigma_3$:

1. Draw a horizontal axis for normal stress $\sigma_n$ and a vertical axis for shear stress $\tau$.
2. Plot $(\sigma_1, 0)$, $(\sigma_2, 0)$, $(\sigma_3, 0)$ on the horizontal axis.
3. Draw circles connecting pairs: one big outer circle from $\sigma_1$ to $\sigma_3$, and two smaller ones.
4. Every possible stress state on any plane through that point lies *on or between* these circles.

Think of it as a clock face. The position tells you normal and shear stress at a given angle. As you rotate the clock hand, you sweep around the circle.

The maximum shear stress jumps right out:
$$
\tau_{\max} = \frac{\sigma_1 - \sigma_3}{2}
$$

No eigenvalue calculation needed. Draw the circle, read the answer. Engineers have been doing this on napkins for a century.

[[simulation mohr-circle]]

## Key results

* The stress tensor is a machine: feed it a surface orientation, get back force per unit area. Its symmetry is angular momentum conservation in disguise.
* Principal stresses are the eigenvalues -- the stress state in the "sweet spot" basis where all shear vanishes.
* Hooke's law in 3D needs just two material constants ($E$ and $\nu$) because an isotropic solid has two independent ways to store elastic energy.
* Mohr's circle is a geometric picture of how stress rotates under change of basis -- maximum shear stress for free.

## Questions

1. Normal strain $\varepsilon_{ii}$ is dimensionless -- it's a ratio of lengths. What does it mean physically if $\varepsilon_{11} = -0.003$?
2. Hooke's law says $\sigma_{ij} = \lambda\varepsilon_{kk}\delta_{ij} + 2\mu\varepsilon_{ij}$. What is the role of the $\lambda\varepsilon_{kk}\delta_{ij}$ term? What would happen to the stress if the material were incompressible?

## Challenge

A thin steel plate is loaded with $\sigma_{11} = 200$ MPa, $\sigma_{22} = -100$ MPa, and $\sigma_{12} = 80$ MPa (plane stress, all other components zero). Draw Mohr's circle, find the principal stresses, find the maximum shear stress, and determine the orientation of the principal axes. Then apply the von Mises criterion: will this stress state cause yielding if the yield strength is 300 MPa?
