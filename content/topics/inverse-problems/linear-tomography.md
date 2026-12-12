# Linear Tomography

Travel time integrates slowness along a ray. Tomography reconstructs a spatial map from many such path integrals.

## Forward Model: Rays Through the Earth

For a ray traveling along path $\gamma$, the travel-time anomaly (how late it is compared to a reference model) is:

$$
t_\gamma = \int_\gamma s(u)\,du,
$$

where $s(u)$ is the slowness anomaly along the path. Slow region? The integral is large. Fast region? Small.

It's like asking a tourist who walked through 50 cities which ones slowed them down. Each tourist only knows about the cities they actually visited — and each answer only lights up a few boxes on the map. But if you have *hundreds* of tourists taking different routes, you can piece together the whole map.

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

Each row of $\mathbf{G}$ is literally one ray's footprint on the grid — the non-zero entries mark which cells that ray passes through, weighted by path length inside each cell.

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

The target is a model that:

* fits the data within its uncertainty
* stays stable under noise
* avoids unrealistic spatial oscillations

If you've been following along, this should feel familiar — it's exactly the Tikhonov formula from the [regularization lesson](./regularization), applied to a concrete problem.

[[simulation ray-smearing-explorer]]

[[simulation linear-tomography]]

---

For fixed rays, $\mathbf{G}$ is independent of slowness. Each row of $\mathbf{G}$ records a ray’s path lengths. If rays bend with the model, $\mathbf{G}$ must be updated.

## Questions
1. In the matrix $\mathbf{G}$ for 2D tomography, what is the physical meaning of the entry $G_{ij}$? Why are most entries zero for typical ray geometries, and why is this sparsity computationally useful?
2. You run a delta-function spike test and find that the recovered image is a horizontal smear rather than a compact blob. What does this tell you about the ray geometry in that region of the model?
3. Explain why a checkerboard pattern that recovers cleanly in the top-left of your image but degrades into a homogeneous gray in the bottom-right is useful information, even if you are primarily interested in a different part of the model.

## Challenge

Design a cross-borehole tomography survey in 2D with a $20 \times 20$ cell grid. Place sources on the left borehole and receivers on the right, then add a second set with sources on the top and receivers on the bottom. Construct $\mathbf{G}$ for each configuration and compute the resolution matrix $\mathbf{R} = \mathbf{G}(\mathbf{G}^T\mathbf{G} + \epsilon^2\mathbf{I})^{-1}\mathbf{G}^T$ for a fixed $\epsilon$. Compare the diagonal of $\mathbf{R}$ (which measures local resolution) between the single-geometry and combined-geometry surveys. How much does adding the second acquisition direction improve resolution in the center versus the edges of the model?
