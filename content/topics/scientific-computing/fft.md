# Fast Fourier Transform

The FFT computes the discrete Fourier coefficients of a finite sequence by reusing smaller transforms.

For a sampled piano chord, the coefficients identify which frequencies contribute and with what amplitudes and phases. A finite observation window limits frequency resolution. Frequencies between bins spread power across neighboring bins.

## The Discrete Fourier Transform

The DFT converts $N$ time-domain samples into $N$ frequency-domain coefficients:

$$
X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i \, kn/N}, \qquad k = 0, 1, \ldots, N-1.
$$

*For each frequency $k$, multiply the signal by a complex sinusoid at that frequency and add everything up. The result tells you how much of that frequency is present.*

The inverse recovers the original:

$$
x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{2\pi i \, kn/N}.
$$

The **power spectrum** $|X_k|^2$ reveals the dominant frequencies.

Why complex exponentials instead of sines and cosines? Because $e^{i\theta} = \cos\theta + i\sin\theta$ packages both into one expression. The math becomes cleaner — like writing coordinates as $(x, y)$ instead of "x units east and y units north."

## The FFT Algorithm

Computing the DFT directly: $O(N^2)$. The Cooley-Tukey algorithm: $O(N \log N)$. Here's the trick — split into even and odd samples:

$$
X_k = \underbrace{\sum_{m=0}^{N/2-1} x_{2m} \, e^{-2\pi i \, k(2m)/N}}_{\text{even-indexed DFT}} + e^{-2\pi i \, k/N} \underbrace{\sum_{m=0}^{N/2-1} x_{2m+1} \, e^{-2\pi i \, k(2m)/N}}_{\text{odd-indexed DFT}}.
$$

*One big DFT = two half-size DFTs + $N$ multiplications. Apply recursively: $N^2 \to N \log N$.*

For $N=10^6$, the ratio $N^2/(N\log_2 N)$ is about $50{,}000$. This compares growth terms. Execution time also depends on implementation, memory access and transform length.

## The Convolution Theorem

$$
\mathcal{F}\{f * g\} = \mathcal{F}\{f\} \cdot \mathcal{F}\{g\}
$$

*Instead of stirring the whole pot for hours (direct convolution), transform both recipes into ingredient lists, multiply them together, and transform back. Same result, fraction of the time.*

The DFT product represents circular convolution. For linear convolution of two length-$N$ sequences, zero-pad both to at least $2N-1$ samples before transforming. The FFT method costs $O(N\log N)$ for a transform length of order $N$.

## Applications

* **Spectral analysis**: periodic components in time series (tides, heartbeats, seismic signals)
* **Filtering**: multiply the spectrum by a transfer function to remove noise
* **Interpolation**: zero-padding refines frequency resolution
* **Image processing**: 2D DFT for compression (JPEG) and enhancement

## Aliasing and the Nyquist Frequency

If you don't sample fast enough, high frequencies disguise themselves as low frequencies. It's like a spinning wheel that looks like it's going backwards in a movie — the camera wasn't sampling fast enough.

The **Nyquist frequency** is $f_s/2$. Ideal uniform samples determine a bandlimited signal if $f_s>2f_{\max}$. At equality, a sinusoid can vanish at every sample.

At 20 samples per second, a 12 Hz sine produces the same samples as a phase-inverted 8 Hz sine. Compare both curves at the sample points.

[[simulation aliasing-slider]]

## Windowing

Real signals are finite. Truncation introduces spectral **leakage** — energy spreads from a true frequency into neighboring bins. **Window functions** (Hann, Hamming, Blackman) taper the signal at the edges to reduce leakage, at a slight cost to frequency resolution.

> **Challenge.** Generate a signal with two frequencies: `x = sin(2*pi*5*t) + 0.5*sin(2*pi*12*t)` sampled at 100 Hz for 1 second. Take the FFT, plot the power spectrum, and find the two peaks. Now add noise and see if you can still find them.

---

## Questions

1. A signal sampled at 1000 Hz. What's the highest frequency the DFT can represent without aliasing, and what happens to a 700 Hz component?
2. For $N=2^{20}$, compare $N^2$ with $N\log_2N$. Why is this ratio only a rough guide to speedup?
3. You want to convolve two length-$10^4$ signals via FFT. Describe the steps and state the operation count.

## Challenge

Generate a noisy signal: three tones at 10 Hz, 35 Hz, and 80 Hz (amplitudes 1, 0.5, 0.3), sampled at 500 Hz for 4 seconds, plus Gaussian noise (std = 0.2). Recover the three frequencies from the power spectrum, then isolate the 35 Hz component with a bandpass filter and reconstruct via inverse FFT.
