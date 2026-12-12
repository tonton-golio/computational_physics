# Generative Adversarial Networks

## The adversarial framework

A generator and a discriminator learn from each other’s errors.

In a **generative adversarial network** (GAN), the **generator** $G$ maps random noise $\mathbf{z} \sim p_z(\mathbf{z})$ to synthetic data $G(\mathbf{z})$, while the **discriminator** $D$ tries to distinguish real from generated samples. Training proceeds as a minimax game:

$$
\min_G \max_D \; \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z} \sim p_z}[\log(1 - D(G(\mathbf{z})))].
$$

At the Nash equilibrium, the generator produces samples indistinguishable from real data, and the discriminator outputs $D(\mathbf{x}) = 1/2$ everywhere -- it genuinely can't tell the difference.

## Architecture

A basic GAN for image generation uses:

* **Generator**: Takes a latent vector $\mathbf{z} \in \mathbb{R}^{d}$ (typically $d = 100$) and maps it through transposed convolutional layers to produce an image. Batch normalization and ReLU in intermediate layers, tanh output.
* **Discriminator**: Takes an image and outputs a single scalar (real/fake probability) through convolutional layers with LeakyReLU and a sigmoid output.

**DCGAN** established the key guidelines: replace pooling with strided convolutions, use batch normalization, remove fully connected hidden layers, ReLU in the generator, LeakyReLU in the discriminator.

```pseudocode
CLASS Generator:
    INIT(latent_dim=100):
        net = SEQUENTIAL(
            LINEAR(latent_dim, 256), BATCH_NORM(256), RELU,
            LINEAR(256, 512), BATCH_NORM(512), RELU,
            LINEAR(512, 784), TANH
        )
    FORWARD(z):
        RETURN RESHAPE(net(z), shape=(-1, 1, 28, 28))
```

## Training challenges

**Mode collapse** occurs when many latent inputs map to a narrow subset of plausible outputs.

**Vanishing gradients.** If $D(G(\mathbf{z})) \approx 0$, the minimax generator loss can saturate. A common alternative trains $G$ to maximize $\log D(G(\mathbf{z}))$.

**Oscillation.** Updating one network changes the objective for the other. The parameters can cycle without converging.

[[simulation adl-gan-training-dynamics]]

## Improved loss functions

**Wasserstein GAN** (WGAN) fixes a deep problem with the original loss. The Jensen-Shannon divergence saturates to a constant when the real and generated distributions don't overlap -- which starves the generator of gradient signal. WGAN replaces it with the Earth Mover distance, a measure of how much "work" is needed to transform one distribution into another:

$$
\min_G \max_{D \in \mathcal{D}} \; \mathbb{E}_{\mathbf{x}}[D(\mathbf{x})] - \mathbb{E}_{\mathbf{z}}[D(G(\mathbf{z}))],
$$

where $\mathcal{D}$ is the set of 1-Lipschitz functions. The Lipschitz constraint is enforced via **gradient penalty** (WGAN-GP). The result: more meaningful loss curves (the loss actually correlates with sample quality) and significantly more stable training.

## Conditional GANs

**Conditional GANs** give both networks additional information $\mathbf{y}$ (like class labels), enabling controlled generation -- producing images of a specific digit, translating between image domains, or generating data with desired physical properties.

## VAE vs GAN: the punchline

VAE draws a smooth map. GAN runs an arms race. The VAE's outputs tend to be blurry because smoothness averages out sharp details. The GAN's outputs tend to be crisp but may ignore entire regions of the data. VAEs optimize a single stable loss; GANs balance a two-player game that can oscillate or collapse. In practice they're complementary -- hybrid approaches like VAE-GAN combine the structured latent space of one with the sharp outputs of the other.

## Applications

GANs have found applications across science and engineering:

* **Image synthesis**: StyleGAN generates photorealistic faces by controlling style at different spatial scales.
* **Data augmentation**: Generating synthetic training data when real samples are scarce.
* **Super-resolution**: SRGAN recovers high-resolution images from low-resolution inputs.
* **Physics simulations**: Fast surrogate generators for expensive Monte Carlo simulations in particle physics and cosmology.

## Key results

* Check both sample quality and coverage of the training distribution.
* A saturated discriminator can leave the minimax generator with little gradient.
* A Wasserstein critic can provide a useful gradient even when the distributions have disjoint support.
