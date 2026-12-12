# Central Limit Theorem and Error Propagation

You average a hundred noisy readings. A colleague repeats the whole experiment a hundred times. Which of you makes an individual estimate more precise, and which of you gets a better picture of its variability?

## The central limit theorem

Suppose one reading $X$ has mean $\mu$ and variance $\sigma^2$. For $n$ independent readings from the same distribution, adding them gives variance $n\sigma^2$. Dividing the sum by $n$ scales its variance by $1/n^2$. Together these give

$$
\operatorname{Var}(\bar X)=\frac{\sigma^2}{n},
\qquad \sigma_{\bar X}=\frac{\sigma}{\sqrt n}.
$$

*To halve the standard deviation of an average, take four times as many readings.* This variance calculation is exact. The **central limit theorem** adds a statement about shape. For finite, nonzero variance, the distribution of $\sqrt n(\bar X-\mu)/\sigma$ approaches a standard Gaussian.

Each reading in the experiment is uniform from 0 to 1, with variance $1/12$. Change **Sample size** from 4 to 16. The predicted width falls from about 0.144 to 0.072. Now increase **Samples** alone. The histogram becomes better populated while its predicted width stays fixed.

[[simulation applied-stats-sim-3]]

When many small, independent sources contribute to a measurement, a Gaussian error model can be a useful approximation.

A dominant term can spoil the approximation. A Cauchy sample mean remains Cauchy at every sample size.

## Error Propagation

You've measured some inputs $x_i$ with uncertainties $\sigma(x_i)$ and you compute a derived quantity $y(x_i)$. What's the uncertainty on $y$?

Measure the radius of a circle with some uncertainty, and you want the area $A = \pi r^2$. The derivative $dA/dr = 2\pi r$ says a 1% error in $r$ becomes roughly a 2% error in $A$. For a sphere's volume ($V = \frac{4}{3}\pi r^3$), that same 1% becomes 3%. The steeper the function, the bigger the amplification.

Formally, for one variable:

$$
\sigma_y \approx \left|\frac{dy}{dx}\right|\sigma_x.
$$

For multiple variables with correlations, using the covariance matrix $V_{ij}$ (from [introduction and concepts](./introduction-concepts)):

$$
\sigma_y^2 \approx \sum_{i,j=1}^n \frac{\partial y}{\partial x_i} \frac{\partial y}{\partial x_j} V_{ij}
$$

If inputs are uncorrelated, only diagonal terms survive. This tells you which measurement dominates the error budget -- improve *that* one.

### Addition

$$
y = x_1 + x_2 \implies \sigma_y^2 = \sigma_{x_1}^2 + \sigma_{x_2}^2 + 2V_{x_1, x_2}
$$

For a sum or difference of uncorrelated inputs, the variances add.

### Multiplication

$$
y = x_1 x_2 \implies \sigma_y^2 \approx (x_2\sigma_{x_1})^2 + (x_1\sigma_{x_2})^2 + 2x_1 x_2 V_{x_1, x_2}
$$

In a gridiron pendulum, brass and steel rods expand together as temperature rises. Their contributions to the effective length have opposite signs, so the common temperature fluctuation partly cancels.

### When Analytical Propagation Fails

Linearization works when the derivatives change little over the uncertainty range. For strong curvature, sample from the joint input distribution and compute the output for each draw. Preserve correlations between inputs.

The rectangle below gives you an exact check. Let the independent, zero-mean errors in the two sides be $u$ and $v$. Expanding $(W+u)(L+v)$ gives an area error of $Lu+Wv+uv$. The three terms have zero covariance with each other, so their variances add.

$$
\sigma_A^2=L^2\sigma_W^2+W^2\sigma_L^2+\sigma_W^2\sigma_L^2.
$$

*The last term comes from the tiny corner rectangle of signed area $uv$ that the linear approximation drops.* Set $W=L=2$ and both uncertainties to 1. Linear propagation gives $\sqrt8\approx2.83$. The exact answer is 3. Compare both with the simulated spread. Gaussian errors this large can also generate negative lengths, a warning about the measurement model.

[[simulation applied-stats-sim-8]]

## Big Ideas

* More readings per average shrink the spread of the averages. More simulated repeats help you measure that spread.
* A calibration offset shared by two readings cancels in their difference and adds in their sum.
* Multiplying uncertain quantities introduces a product of errors even when the inputs are independent.

## What Comes Next

[Simulation methods](./simulation-fitting) turn a model for your input errors into repeated virtual measurements. You can compare the simulated output with a formula when you have one and inspect the whole distribution when a single uncertainty is inadequate.

## Check Your Understanding

1. You measure $L = 10.0 \pm 0.2$ cm for the side of a square. What's the uncertainty on the area? Show how the derivative formula gives a factor of 2, and explain in words why squaring amplifies relative error.
2. Two correlated quantities with $V_{xy} < 0$. How does this affect the uncertainty on $z = x + y$? Can the total uncertainty be smaller than either individual one?
3. "If I average enough measurements, the CLT guarantees Gaussianity, no matter what." When is this wrong?

## Challenge

Design an experiment to measure the volume of a small irregular rock using a ruler and a graduated cylinder. Write down the formula, identify all inputs and uncertainties, and propagate them. One of your measurements enters as a *difference* (water level before and after). What does this do to the relative uncertainty compared to measuring a rectangular block?
