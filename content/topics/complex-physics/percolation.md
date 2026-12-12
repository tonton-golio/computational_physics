# Percolation

Occupy each site of a lattice independently with probability $p$. Neighboring occupied sites form clusters. At low density a path soon runs into an empty site. At high density a single connected cluster can span the sample.

## Site percolation

In an infinite lattice the threshold $p_c$ marks the onset of an infinite connected cluster. In a finite sample the probability of a crossing changes smoothly with $p$. Its transition becomes sharper as the lattice grows.

| Lattice | Site threshold |
| --- | --- |
| Square | 0.5927 |
| Triangular | 0.5000 |
| Honeycomb | 0.6962 |

The square lattice below starts close to its threshold. Hold the seed fixed and increase $p$ until a connected path reaches from the top row to the bottom. Change the seed and repeat.

[[simulation percolation]]

## Critical exponents

Just above the threshold, the fraction of sites in the infinite cluster grows as $P_\infty\sim(p-p_c)^\beta$. On either side of the transition the mean size of the finite cluster containing a randomly chosen occupied site grows as $|p-p_c|^{-\gamma}$ when infinite-cluster sites are excluded. The correlation length scales as $\xi\sim|p-p_c|^{-\nu}$.

In two dimensions, $\beta=5/36$, $\gamma=43/18$ and $\nu=4/3$. These exponents are shared by the three lattices in the table even though their thresholds differ. At criticality the mass of a large cluster grows with a [fractal dimension](./fractals) smaller than two.

## Branching on a tree

An infinite Bethe lattice has $z$ neighbors per site and no loops. After the first step, each occupied site has $z-1$ forward neighbors. The expected number of occupied descendants is $(z-1)p$. Setting this equal to one gives

$$
p_c=\frac{1}{z-1}.
$$

For degree three, compare an occupation probability just below one-half with one just above. A finite tree can reach its outer generation on either side of the infinite-tree threshold.

[[simulation bethe-lattice]]

The tree yields mean-field order-parameter and susceptibility exponents $\beta=1$ and $\gamma=1$. On the planar triangular lattice, a different argument gives the site threshold $1/2$. In a rhombus, an occupied crossing in one direction excludes a vacant crossing in the other. At $p=1/2$, interchanging the two colors leaves the distribution unchanged.

## Challenge

Label clusters on a square lattice with a union–find algorithm. For several lattice sizes, estimate the fraction of samples with a top-to-bottom crossing as a function of $p$. Compare the widths of the transitions.
