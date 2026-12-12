# Bayesian Inversion — Why Regularization Works

A prior makes the preferences in [regularization](./regularization) explicit. The likelihood updates those preferences using the measurements.

## Regularization as a Gaussian Prior

Minimizing the Tikhonov objective

$$
E_\epsilon(\mathbf{m}) = \|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2
$$

is equivalent, under the Gaussian assumptions below, to finding the peak of this posterior density.

$$
p(\mathbf m\mid\mathbf d)\propto\rho_m(\mathbf m)L(\mathbf m),\qquad L(\mathbf m)=p(\mathbf d\mid\mathbf m).
$$

Assume independent Gaussian noise with covariance $\sigma_d^2 I$ and a zero-mean Gaussian prior with covariance $\sigma_m^2 I$. Multiplying the negative log posterior by $2\sigma_d^2$ and dropping constants gives the stated objective with $\epsilon=\sigma_d/\sigma_m$.

Try a single unknown $m$ measured directly, with prior mean 0, prior standard deviation 2, data value 3 and noise standard deviation 1. Multiply the two Gaussian curves. Their exponents add, so completing the square gives

$$
\frac{m^2}{4}+(3-m)^2=\frac54(m-2.4)^2+1.8.
$$

*The posterior is centered at 2.4 and its standard deviation is $\sqrt{4/5}\approx0.89$.* The coefficient $5/4$ is the **precision**, or inverse variance. It adds the prior precision $1/4$ to the measurement precision $1$.

Raise **Noise std** to 2. Now the two curves have equal widths. Predict the new center before checking the plot.

[[simulation prior-likelihood-posterior]]

---

## Weighted Formulation: Data and Model Covariance

Independent prior components with equal variance favor small amplitudes. Spatial smoothness requires additional structure in the prior, such as a correlation between neighboring cells.

Some seismometers are more precise than others. Some model parameters are better constrained by geology than others. To handle this, introduce **data covariance** $\mathbf{C}_D$ and **model covariance** $\mathbf{C}_M$:

$$
\mathbf{V}^T\mathbf{V} = \mathbf{C}_D^{-1}, \qquad \mathbf{W}^T\mathbf{W} = \mathbf{C}_M^{-1}.
$$

Transform to "whitened" variables:

$$
\bar{\mathbf{d}} = \mathbf{Vd}, \qquad \bar{\mathbf{m}} = \mathbf{Wm}, \qquad \bar{\mathbf{G}} = \mathbf{VGW}^{-1}.
$$

In these coordinates the objective is $\|\bar{\mathbf d}-\bar{\mathbf G}\bar{\mathbf m}\|^2+\|\bar{\mathbf m}\|^2$. The weights already include the uncertainties. Correlated errors matter too. Two sensors sharing a calibration drift can agree closely even when both readings are off.

---

## The Linear-Gaussian Closed Form

For a linear forward model, a zero-mean Gaussian prior and independent Gaussian noise, the posterior is Gaussian. Its covariance $C$ and mean $\hat m$ satisfy

$$
C^{-1}=G^T C_D^{-1}G+C_M^{-1},\qquad \hat m=C G^T C_D^{-1}d.
$$

The mean is also the mode. With the measurement geometry and covariances fixed, the observed data shift the mean without changing $C$. This lets us compare uncertainty in a chosen model quantity before collecting the data.

---

## From Point Estimates to Posterior Exploration

What if two distinct fault geometries predict almost the same surface signal? The posterior can have two peaks. A mean halfway between them might predict a signal that fits neither observation.

In the next experiment each walker proposes a random move and uses the change in posterior density to decide whether to take it. Set **Walkers** to 1 and **Step size** to 0.05, then compare with four walkers at step size 1. Look for individual paths that cross between the peaks. A pooled sample can cover both even when each walker stays near its starting point.

[[simulation posterior-walker-arena]]

## Big Ideas

* For a linear observation with Gaussian errors and a Gaussian prior, the measurement geometry and uncertainties determine the posterior width.
* For a posterior with separate peaks, inspect the samples as well as the mean.

## What Comes Next

[Iterative methods](./tikhonov) find a posterior peak when the matrix is too large to store. [Monte Carlo methods](./monte-carlo-methods) explore the spread around it.

## Let's Make Sure You Really Got It

1. Show explicitly why minimizing the Tikhonov objective $\|\mathbf{d} - \mathbf{Gm}\|^2 + \epsilon^2\|\mathbf{m}\|^2$ is equivalent to maximizing a posterior probability with a zero-mean Gaussian prior on $\mathbf{m}$ and Gaussian noise on $\mathbf{d}$. What assumptions are required?
2. In the weighted formulation, why is it important to whiten the data before solving the standard Tikhonov problem? What goes wrong if you ignore the off-diagonal structure in $\mathbf{C}_D$?
3. The posterior distribution over a model with a million parameters cannot be visualized directly. How would you extract useful scientific conclusions from it?
