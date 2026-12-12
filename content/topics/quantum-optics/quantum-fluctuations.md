# Quantum Fluctuations and Quadrature Operators

## Vacuum field variance

The cavity vacuum has zero photons and zero mean field. Away from the mode nodes, its electric field has finite variance.

## Field moments

Take a number state $\Ket{n}$ and compute the average electric field:

$$
\langle\hat{\vec{E}}\rangle = \Braket{n|\hat{\vec{E}}|n} = \sqrt{\frac{\hbar\omega}{\epsilon_0 V}}\sin(kz)\,\Braket{n|(\hat{a} + \hat{a}^\dag)|n} = 0
$$

The terms $\hat a^2$ and $(\hat a^\dag)^2$ have zero expectation in a number state. The remaining two terms give $n+1$ and $n$.

$$
\langle\hat{\vec{E}}^2\rangle = \frac{\hbar\omega}{\epsilon_0 V}\sin^2(kz)(2n+1)
$$

In vacuum the variance is $\hbar\omega/(\epsilon_0 V)$ at an antinode. Averaging $\sin^2(kz)$ over the cavity halves this value.

## Quadrature operators

To track these fluctuations properly, we introduce the **quadrature operators** -- the quantum analogs of the two components of a classical oscillation:

$$
\hat{X}_1 = \frac{\hat{a} + \hat{a}^\dag}{2}, \qquad \hat{X}_2 = -i\frac{\hat{a} - \hat{a}^\dag}{2}
$$

They're proportional to the "position" $\hat{q}$ and "momentum" $\hat{p}$ of our field oscillator. Both are Hermitian (observable!), and they don't commute:

$$
[\hat{X}_1, \hat{X}_2] = \frac{i}{2}
$$

You can rewrite the electric field in terms of quadratures:

$$
\hat{E}_x = 2\sqrt{\frac{\hbar\omega}{\epsilon_0 V}}\sin(kz)\left[\hat{X}_1\cos\omega t + \hat{X}_2\sin\omega t\right]
$$

Think of $\hat{X}_1$ and $\hat{X}_2$ as the two "directions" the field can wiggle. Measuring one necessarily fuzzes up the other.

## The uncertainty bound

Because the quadratures don't commute, Heisenberg gives us a hard floor:

$$
\langle(\Delta\hat{X}_1)^2\rangle\,\langle(\Delta\hat{X}_2)^2\rangle \ge \frac{1}{16}
$$

This isn't a statement about your instruments being lousy. It's a structural feature of the quantum field. You *cannot* know both quadratures precisely, no matter how clever you are.

The vacuum saturates the bound. Each quadrature has variance $1/4$.

## Key results

* Number states have zero average field but nonzero variance -- the field fluctuates even when its mean is silent.
* The quadrature operators $\hat{X}_1$ and $\hat{X}_2$ decompose the field into two oscillation components; measuring one unavoidably disturbs the other.
* The uncertainty product $\langle(\Delta\hat{X}_1)^2\rangle\langle(\Delta\hat{X}_2)^2\rangle \ge 1/16$ is not an instrumental limitation -- it's built into the structure of the quantum field.

## Questions

1. For $\Ket{n}$, the mean field is zero but the mean-square field grows with $n$. What's physically fluctuating, and why do more photons produce *larger* fluctuations rather than a more definite field?
2. Why are $\hat{X}_1$ and $\hat{X}_2$ called "quadratures"? What does measuring one versus the other physically correspond to?

## Challenge

Write a Python script that computes $\langle(\Delta\hat{X}_1)^2\rangle$ and $\langle(\Delta\hat{X}_2)^2\rangle$ for the vacuum state $\Ket{0}$ and for superposition states $\Ket{\psi} = c_0\Ket{0} + c_1\Ket{1}$ using matrix representations in a truncated Fock space. Verify that the vacuum saturates the uncertainty bound. Then sweep over different $(c_0, c_1)$ values and find which superpositions are also minimum-uncertainty states.
