# Fractals

At the percolation threshold, a connected cluster contains holes on scales from a lattice spacing up to the sample size. Its mass grows more slowly with radius than the area of a disk.

## Fractal dimension

If the mass inside a region of size $L$ scales as $M(L) \sim L^{d_f}$, the exponent $d_f$ is its mass dimension. An ideal uniform sheet has $d_f=2$. A two-dimensional critical percolation cluster has $d_f=91/48$.

For an exactly self-similar construction with $N$ pieces, each scaled by $r$, the similarity dimension satisfies $Nr^{d_f}=1$. Each segment of a Koch curve becomes four segments of one-third the length, giving $d_f=\log 4/\log 3$. For the Sierpiński triangle, three copies at half scale give $d_f=\log 3/\log 2$.

## The Mandelbrot set

Start at $z_0=0$ and choose a complex number $c$. The Mandelbrot set consists of the values of $c$ for which the iteration stays bounded:

$$
z_{n+1}=z_n^2+c.
$$

Once $|z_n|>2$, the orbit will escape. A finite iteration limit leaves some slowly escaping points unresolved. Select **Boundary detail** and increase the limit to see which points change classification.

[[simulation mandelbrot-fractal]]

## Measuring dimension by box counting

Cover an image with a grid of box width $\epsilon$. Count the boxes $N(\epsilon)$ that intersect the object. If $N(\epsilon)\propto \epsilon^{-d}$, the slope of $\log N$ against $\log(1/\epsilon)$ estimates $d$.

The experiment counts boxes touching the **filled set**. At exponent two the Mandelbrot set contains a disk, so its box dimension is two. A fit over a few coarse grids can yield a smaller slope. Measuring only the boundary requires a different mask.

[[simulation fractal-dimension]]

## Challenge

Generate a critical percolation cluster on a large square lattice. Fit its box-counting slope between the pixel scale and the system size. Change the fitting interval and compare your estimates with $91/48$.
