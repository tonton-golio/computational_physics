# Generative Adversarial Networks (Extension)

A discriminator learns to distinguish generated samples from training data. Its gradients guide the generator.

## The adversarial game

A GAN trains two neural networks simultaneously:

* A **generator** $G$ takes random noise $z$ and produces a synthetic sample $G(z)$. Its goal is to fool the discriminator.
* A **discriminator** $D$ receives both real samples and fakes. Its goal is to tell them apart.

The two play a min-max game:

$$
\min_G \max_D \; \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
$$

At the ideal equilibrium the generated distribution matches the data distribution. With equally likely classes the best discriminator then achieves 50% accuracy.

## Mode collapse

A generator can fool the current discriminator with a few convincing outputs. When many latent inputs yield nearly identical samples, the model has lost diversity.

For a face generator, compare identities across a batch. Sharp images of the same three people can hide poor coverage of the population.

## Challenge

Train a GAN on five well-separated Gaussian clusters in 2D. Assign each generated point to its nearest center and compare cluster frequencies with the training mixture. How do the relative learning rates and the number of discriminator updates affect coverage?
