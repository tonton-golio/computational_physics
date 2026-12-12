# Linear Tomography

A pulse crosses two rock layers and arrives a millisecond late. Which layer slowed it down? A second pulse following the same path gives you a better clock reading. A second pulse crossing just one layer can tell you where the delay occurred.

## Forward Model: Rays Through the Earth

For a ray traveling along path $\gamma$, the travel-time anomaly (how late it is compared to a reference model) is:

$$
t_\gamma = \int_\gamma s(u)\,du,
$$

Slowness is the reciprocal of speed. Here $s(u)$ is the difference from a reference slowness, in seconds per meter. A positive contribution means a delay. A faster region contributes a negative time anomaly and can cancel a delay elsewhere on the ray.

---

## From Rays to Matrix Form

Discretize the Earth into a grid of cells. Each cell has an unknown slowness anomaly. Each ray passes through some cells and misses others. This turns the continuous integral into a matrix equation:

$$
\mathbf{d} = \mathbf{Gm}.
$$

* **Rows** of $\mathbf{G}$: one per ray (measurement)
* **Columns** of $\mathbf{G}$: one per grid cell (unknown)
* **Entry** $G_{ij}$: the length of ray $i$ inside cell $j$ (zero if the ray misses that cell)
* $\mathbf{m}$: unknown slowness anomalies in each cell
* $\mathbf{d}$: measured travel-time anomalies

Most entries of $\mathbf{G}$ are zero — each ray only crosses a small fraction of the grid. This sparsity is what makes large-scale tomography computationally feasible.

---

## Building the Sensitivity Matrix

Imagine two cells of equal width. A ray crosses 100 m of each. With slowness anomalies $m_1$ and $m_2$, a 1 ms delay tells you

$$
100m_1+100m_2=0.001.
$$

A second ray crosses 100 m of the first cell alone and arrives 0.4 ms late. Its row is $(100,0)$, so $m_1=4\times10^{-6}$ s/m. The other cell accounts for the remaining 0.6 ms, giving $m_2=6\times10^{-6}$ s/m.

In the explorer, compare **surface to surface** and **combined** coverage. Look for deep cells that acquire new crossings. The heatmap counts samples along paths. A high count can still come from nearly parallel rays that measure much the same combination of cells.

[[simulation ray-smearing-explorer]]

---

## Synthetic Experiment: Test Before You Trust

A reliable inversion workflow always starts with **synthetic data**. You know the answer, so you can check whether your method recovers it.

1. Define a "true" anomaly model (something with clear features)
2. Compute noiseless data: $\mathbf{d}_{\text{true}} = \mathbf{Gm}_{\text{true}}$
3. Add controlled noise: $\mathbf{d}_{\text{obs}} = \mathbf{d}_{\text{true}} + \boldsymbol{\eta}$
4. Recover $\hat{\mathbf{m}}$ and compare with the truth

This reveals where your setup has resolving power and where it doesn't — *before* you ever touch real data. Skip this step and you're flying blind.

---

## Inversion: Regularized Reconstruction

Tomographic systems are typically underdetermined (more unknowns than data) and noisy. So we use regularized inversion:

$$
\hat{\mathbf{m}} = (\mathbf{G}^T\mathbf{G} + \epsilon^2\mathbf{I})^{-1}\mathbf{G}^T\mathbf{d}_{\text{obs}}.
$$

The [penalty](./regularization) here shrinks poorly constrained amplitudes. Each ray in this simplified grid model assigns unit weight to every cell it visits. A cell that no ray touches has a zero column in $\mathbf G$, so the penalty places its estimate at zero.

Set **Grid Size** to 12 and **Anomaly Col** to 5. Compare rows 8 and 2. At row 2 the entire patch lies between the ray families. Even taking **Smoothing** down to 0.01 can't recover a signal that never reached a receiver.

[[simulation linear-tomography]]

---

For fixed rays, $\mathbf{G}$ is independent of slowness. Each row of $\mathbf{G}$ records a ray’s path lengths. If rays bend with the model, $\mathbf{G}$ must be updated.

## Big Ideas

* Coverage tells you where rays go. Resolution tells you which nearby features you can distinguish.
* For noiseless synthetic data, substitute $\mathbf d=\mathbf G\mathbf m$ into the inversion. The resulting **model resolution matrix** maps the true grid to the reconstructed grid.

$$
\mathbf R=(\mathbf G^T\mathbf G+\epsilon^2\mathbf I)^{-1}\mathbf G^T\mathbf G.
$$

*Column $j$ is the image of a unit spike in cell $j$. Its diagonal entry measures how much returns to the original cell. The other entries show where the rest spreads.*

## What Comes Next

When rays bend or several models fit equally well, a single reconstruction can hide uncertainty. [Monte Carlo methods](./monte-carlo-methods) let you explore alternative maps.

## Let's Make Sure You Really Got It

1. In the matrix $\mathbf{G}$ for 2D tomography, what is the physical meaning of the entry $G_{ij}$? Why are most entries zero for typical ray geometries, and why is this sparsity computationally useful?
2. You run a delta-function spike test and find that the recovered image is a horizontal smear rather than a compact blob. What does this tell you about the ray geometry in that region of the model?
3. Explain why a checkerboard pattern that recovers cleanly in the top-left of your image but degrades into a homogeneous gray in the bottom-right is useful information, even if you are primarily interested in a different part of the model.

## Challenge

Design a cross-borehole tomography survey in 2D with a $20 \times 20$ cell grid. Place sources on the left borehole and receivers on the right, then add a second set with sources on the top and receivers on the bottom. Construct $\mathbf{G}$ for each configuration and compute the model resolution matrix above for a fixed $\epsilon$. Compare the diagonal of $\mathbf{R}$ (which measures local resolution) between the single-geometry and combined-geometry surveys. How much does adding the second acquisition direction improve resolution in the center versus the edges of the model?
