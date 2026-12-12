# Self-Organized Criticality

A grain added to a stable pile may stay where it lands or trigger a cascade across the lattice. In a slowly driven system with open boundaries, input is balanced over time by grains lost at the edges. This is a model of **self-organized criticality**.

## The Bak–Tang–Wiesenfeld sandpile

Add one grain to a random site on a square grid. A site with four or more grains topples, sending one grain in each of four directions:

$$
z_i \to z_i-4, \qquad z_j \to z_j+1 \quad \text{for each neighboring site } j.
$$

A grain sent beyond the boundary leaves the grid. Resolve every unstable site before adding the next grain. The avalanche size $s$ counts all topplings caused by one addition, including repeated topplings of the same site.

[[simulation sandpile-model]]

After the initial transient, small avalanches are common and large ones are rare. A power-law model $P(s)\propto s^{-\tau}$ describes scale-free behavior over a range of sizes. A finite grid limits that range. Compare the histograms from two grid sizes after similar numbers of additions per site.

## The Bak–Sneppen model

Give each of $N$ sites on a ring a fitness drawn uniformly from $[0,1]$. At each step, replace the smallest fitness and those of its two neighbors with fresh draws. Changing a neighbor can create the next minimum nearby.

[[simulation bak-sneppen]]

In large rings most stationary fitness values lie above a threshold near 0.667. An avalanche can be defined as a run of steps during which the minimum stays below a chosen threshold.

## First-return times

A simple symmetric random walk illustrates how local updates produce a broad distribution of event durations. Starting at zero, it can first return only after an even number of steps. For large $n$,

$$
P(T=2n)\propto n^{-3/2}.
$$

[[simulation random-walk-first-return]]

A walk ends its excursion at the first return. A sandpile avalanche ends when no site is unstable. The analogy identifies a stopping rule. The exponent for a one-dimensional walk alone does not determine the avalanche exponent of a two-dimensional pile.

## Challenge

Track the number of grains lost at the boundary as the pile evolves. Over a long run, compare the input, total loss and change in stored grains. Why can a steady pile still have large avalanches?
