# Fast Fourier Transform

A sensor records a vibrating string 20 times a second. Your plot shows eight cycles per second. Could the string actually be vibrating twelve times a second? Even a perfect recording at that rate can leave you guessing.

The **discrete Fourier transform** (DFT) measures how strongly each sampled wave matches your data. The **fast Fourier transform** (FFT) computes the same coefficients by reusing smaller transforms.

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

The **power spectrum** $|X_k|^2$ reveals the dominant frequencies. Bin $k$ fits $k$ cycles into the record of duration $T=N/f_s$, where $f_s$ is the sampling rate. Adjacent bins are $1/T$ hertz apart. For real samples the bins above $N/2$ mirror the negative frequencies, so a single sine usually makes a pair of peaks.

Why complex exponentials instead of sines and cosines? Because $e^{i\theta} = \cos\theta + i\sin\theta$ packages both into one expression. The math becomes cleaner — like writing coordinates as $(x, y)$ instead of "x units east and y units north."

## The FFT Algorithm

Write the sum for even $N$ in two piles, one for even sample indices and one for odd. Substituting $n=2m$ gives a DFT of length $N/2$, which we'll call $E_k$. Substituting $n=2m+1$ gives another one, $O_k$, with an extra phase factor $w_k=e^{-2\pi i k/N}$.

Both smaller transforms repeat after $N/2$ bins, but the phase factor flips sign. For $0\le k<N/2$ you get two answers from the same pair of numbers.

$$
\begin{aligned}
X_k &= E_k + w_k O_k,\\
X_{k+N/2} &= E_k - w_k O_k.
\end{aligned}
$$

*One addition and one subtraction give you both bins once you've computed the product.* For a power of two, you can keep splitting until each transform has one sample. Each of the $\log_2 N$ levels costs $O(N)$ work, down from $O(N^2)$ for the direct sum.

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
* **Interpolation** by zero-padding samples the same spectrum more densely. To separate nearby tones, record for longer.
* **Image processing** uses two-dimensional transforms to identify repeating patterns in space.

## Aliasing and the Nyquist Frequency

If you don't sample fast enough, high frequencies disguise themselves as low frequencies. It's like a spinning wheel that looks like it's going backwards in a movie — the camera wasn't sampling fast enough.

The **Nyquist frequency** is $f_s/2$. Ideal uniform samples determine a bandlimited signal if $f_s>2f_{\max}$. At equality, a sinusoid can vanish at every sample.

Set the signal to 12 Hz and the sampling rate to 20 Hz. At the $n$th sample, subtracting $n$ complete cycles changes nothing.

$$
\sin(2\pi\,12n/20)=-\sin(2\pi\,8n/20).
$$

*Both waves pass through every sample.* The apparent frequency is 8 Hz and the minus sign flips the phase. Raise the sampling rate to 24 Hz, then 25 Hz. Why does the spectrum vanish at exactly 24? Each sample catches this sine wave at a zero crossing.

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
