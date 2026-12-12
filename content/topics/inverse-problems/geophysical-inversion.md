# Geophysical Inversion Examples

Imagine walking across a buried fault with a sensor that measures how gravity changes from place to place. The rocks stay hidden. You get a row of numbers. Could a thin layer with a large density contrast produce the same signal as a thick layer with a smaller contrast?

To find out, build a **forward model** that predicts the signal for each proposed underground structure. Then use [Monte Carlo sampling](./monte-carlo-methods) to explore several structures that fit the measurements.

## A buried fault

Picture a vertical boundary separating two rock formations. The density difference across that boundary can vary with depth.

[[figure vertical-fault-diagram]]

The first simulation divides the rock into five stacked slabs. Each has a height and a density contrast $\Delta\rho$. The heights determine the depths of the slab tops and bases. At horizontal distance $x$ from the fault, one slab contributes a gravity gradient

$$
d(x)=G\,\Delta\rho\,
\ln\!\left(\frac{x^2+z_{\rm base}^2}{x^2+z_{\rm top}^2}\right),
$$

where $G$ is the gravitational constant. Add the five contributions to predict a reading at each of the 18 stations.

*Doubling the density contrast doubles that slab's signal. Changing its height also shifts the slabs underneath it.* This makes height harder to infer. In fact, if adjacent slabs have the same density contrast, their logarithms add and the shared boundary cancels out entirely.

### Read the traces before trusting the fit

Each walker starts from a different stack and proposes changes to heights and densities. The **loss** sums the squared differences between predicted and observed readings, each scaled by the noise variance.

$$
L=\frac12\sum_j\left(\frac{d_j^{\rm obs}-d_j^{\rm pred}}{\sigma}\right)^2.
$$

A move that lowers the loss is accepted. If it raises the loss by $\Delta L$, the walker accepts with probability $\exp(-\beta\Delta L)$. Leave **Beta** at 1 and compare **Density step** values of 10 and 150. Which setting lets the walkers move often? Which brings the loss down faster?

[[simulation vertical-fault-mcmc]]

Inspect the observed and predicted curves for a systematic gap. Then change **Seed** and compare the scatter of height and density for the first slab. If different runs settle in different places or the loss is still falling after burn-in, the sample spread is a poor guide to uncertainty. These short runs also clip proposals at fixed bounds, which can distort the distribution near the edges.

## A separate experiment with depth and slip

Can two parameters compensate for each other? The next experiment uses a simpler synthetic signal. For depth $D$ and slip $s$ it predicts

$$
u(x)=\frac{sD}{D^2+x^2}.
$$

Near the fault, where $x\ll D$, you mainly measure $s/D$. Double both parameters and that ratio stays the same. Far away, where $x\gg D$, you mainly measure $sD/x^2$. The same change now quadruples the signal. Stations at different distances help distinguish the two explanations.

Set **Samples** to 800 and raise **Noise** from 0.05 to 0.20. Compare the ranges on the axes. Can you see which pairs occur together from the two individual histograms alone?

[[simulation tradeoff-cloud]]

## Ice hiding the bedrock

A glacier's surface elevation is easy to map from above. Subtract the ice thickness and you have the bed elevation. But how do you estimate the thickness?

[[figure glacier-valley-diagram]]

Ice is less dense than the rock it displaces. A thicker column of ice can produce a more negative gravity anomaly. Gravity also responds to nearby columns. In the simplified model below, each station sees a weighted average of thicknesses $h_i$.

$$
d_j=-a\sum_i K_{ji}h_i,\qquad \sum_i K_{ji}=1.
$$

The scale $a$ converts thickness to anomaly. For a uniform thickness of 200 m and the default scale of 0.16, every prediction is $-32$. Widening the averaging kernel leaves this uniform prediction alone. What happens to a narrow trench?

The inversion penalizes squared second differences $(h_{i+1}-2h_i+h_{i-1})^2$. A straight slope costs nothing, while an abrupt bend costs a lot. This is a choice about which beds you consider plausible.

Compare **Kernel width** at 120 m and 700 m with **Smoothness** fixed. Then return to 320 m and change only **Smoothness**. The first control changes which features the sensor can detect. The second changes which profiles the inversion favors.

[[simulation glacier-thickness-mcmc]]

The 10th to 90th percentiles describe the predicted gravity anomalies across retained samples. Check the separate thickness plot for the best sample and the mean profile. Similar predictions can hide differences between the profiles that generated them.

## Big Ideas

* A boundary between layers with identical density contrast leaves no signal in this fault model.
* The joint scatter plot shows which parameter combinations survive. Separate histograms lose that pairing.
* A smooth reconstruction may reflect the sensor's averaging, a penalty on curvature, or both.

## What Comes Next

[Information and entropy](./information-entropy) asks how much a measurement changed the range of plausible models. That gives you a way to compare proposed experiments before installing any sensors.

## Let's Make Sure You Really Got It

1. Add the two slab logarithms when the first base and second top share a depth. Why does that depth drop out for equal density contrasts?
2. If every station in the depth and slip experiment is close to the fault, where would you put one more station? Why?
3. Can the glacier's prediction band be narrow while the thickness profile remains uncertain? Give two changes to nearby thicknesses that might cancel in the weighted average.

## Challenge

Build two synthetic glacier profiles, one flat and one with a narrow trench. Use the same stations and noise level to predict observations from each. Widen the averaging kernel until the difference between the predictions becomes comparable to the measurement noise. Repeat with a trench twice as wide. Which change helps you detect the original trench more, adding a nearby station or halving the noise?
