# Generative Adversarial Networks (Extension)

Your detector records three peaks in an energy spectrum. You train a generator to imitate it. Every simulated event lands neatly inside a real peak, yet two peaks have disappeared. How can individual events look right while the physics looks wrong?

## The adversarial game

A GAN trains two neural networks simultaneously:

* A **generator** $G$ takes random noise $z$ and produces a synthetic sample $G(z)$. Its goal is to fool the discriminator.
* A **discriminator** $D$ receives both real samples and fakes. Its goal is to tell them apart.

Suppose real and generated samples arrive equally often. In one small energy bin, let $p$ and $q$ be their respective probabilities of landing there. The discriminator assigns a probability $d$ that an event in this bin is real. Its contribution to the log score, up to a common factor, is

$$
S(d)=p\log d+q\log(1-d).
$$

For $p,q>0$, setting $S'(d)=p/d-q/(1-d)=0$ gives the maximum at

$$
d^*=\frac{p}{p+q}.
$$

*The discriminator estimates the fraction of events in the bin that came from the detector.* If the generator visits a bin three times too often, $d^*=1/4$. If the distributions match, $d^*=1/2$ in every occupied bin.

Summing the scores over bins gives the original adversarial objective. The discriminator maximizes it while the generator tries to minimize it.

$$
\min_G\max_D\left[
\mathbb E_x\log D(x)+
\mathbb E_z\log(1-D(G(z)))
\right].
$$

During a generator update, hold the discriminator's weights fixed. Backpropagation through its input tells the generator how a small shift in a synthetic event changes the score.

## Mode collapse

A generator can fool the current discriminator with a few convincing outputs. When many latent inputs yield nearly identical samples, the model has lost diversity.

In the simulation, the target mixes three peaks with equal probability. Run **Full Training** until all three appear, then pause before epoch 200. Enable **Force mode collapse** and choose **Train 5 steps**. Which peak survives? Check **Diversity**, the average absolute distance between pairs of generated values.

[[simulation aml-gan-forger-arena]]

The demo moves the parameters of three Gaussian peaks toward known targets and lets you force a failure. A real GAN has to infer how to move from the discriminator alone. A broad single peak could also give a large diversity score, so compare the probability in each peak as well.

## So what did we really learn?

* A discriminator can detect a frequency error even when every individual sample looks plausible.
* A weak discriminator can also score 50% accuracy. Test coverage independently.

## What Comes Next

The same habit applies across the models in this topic. Decide which observable matters, hold back fresh measurements and check the prediction against them. Here that might mean the relative populations of three energy levels.

## Check Your Understanding

1. What probability would an ideal discriminator assign in a bin the generator never visits but the detector does?
2. Could a generator get the mean energy exactly right and still miss two peaks?

## Challenge

Train a GAN on five well-separated Gaussian clusters in 2D. Assign each generated point to its nearest center and compare cluster frequencies with the training mixture. How do the relative learning rates and the number of discriminator updates affect coverage?
