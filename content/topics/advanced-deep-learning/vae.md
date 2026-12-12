# Variational Autoencoders

Imagine compressing a detector image to two numbers, then decoding those numbers back into pixels. You can check how well the image survives. But where should you put a new point in that two-dimensional space if you want to generate a plausible image?

## Standard autoencoders

An **autoencoder** encodes $\mathbf{x}$ as a latent vector $\mathbf{z}$ and decodes it to reconstruct the input.

$$
\mathbf{z} = f_\phi(\mathbf{x}), \qquad \hat{\mathbf{x}} = g_\theta(\mathbf{z}).
$$

Training minimizes reconstruction loss: $\mathcal{L} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2$.

Start with a linear example. Principal component analysis (PCA) chooses a line through the data mean that minimizes the sum of squared perpendicular distances. Turn on **Show Projection onto PC1**. Each projected point can be stored using one coordinate along the line. The segment back to the original point shows its reconstruction error. Increase **Cluster Spread**. Which clusters become hard to distinguish from the projected points alone?

[[simulation adl-pca-demo]]

A nonlinear decoder can bend that line into a curve. Reconstruction loss alone leaves the distribution of latent codes unspecified. A continuous decoder can still produce implausible outputs in regions rarely visited during training.

## The VAE idea

A **variational autoencoder** (VAE) represents an input by a distribution of possible codes. The encoder predicts a mean and a variance for each coordinate. With independent Gaussian coordinates,

$$
q_\phi(\mathbf z\mid\mathbf x)=
\mathcal N\!\left(\boldsymbol\mu_\phi(\mathbf x),
\mathrm{diag}(\boldsymbol\sigma_\phi^2(\mathbf x))\right).
$$

During training we draw a code from this distribution and ask the decoder to reconstruct the image. When generating a fresh example, we have no image to encode. We draw from a simple **prior** $p(\mathbf z)$, typically a standard normal. How can we encourage the decoder to work on those draws too?

## The evidence lower bound

The model assigns a likelihood to the image by averaging over every possible code. Write $q$ for the encoder distribution. Multiply and divide the integrand by $q$ to express that average using samples we can draw

$$
p_\theta(\mathbf x)
=\mathbb E_q\left[\frac{p_\theta(\mathbf x\mid\mathbf z)p(\mathbf z)}{q(\mathbf z)}\right].
$$

The log of a positive average is at least the average of the logs. Applying this inequality and expanding the logarithm gives the **evidence lower bound** (ELBO)

$$
\log p_\theta(\mathbf x)\ge
\mathbb E_q[\log p_\theta(\mathbf x\mid\mathbf z)]
-D_{\mathrm{KL}}(q\|p).
$$

*The first term rewards accurate reconstruction. The second charges the encoder for deviating from the prior.* Here $D_{\mathrm{KL}}(q\|p)=\mathbb E_q[\log(q/p)]$. Training usually **minimizes the negative ELBO**, so the divergence enters the loss with a plus sign.

## Reconstruction vs KL: Beta-VAE

**Beta-VAE** weights the divergence penalty relative to the reconstruction loss.

$$
\mathcal{L}_{\beta\text{-VAE}} = \mathbb{E}[-\log p_\theta(\mathbf{x}|\mathbf{z})] + \beta \cdot D_{\text{KL}}(q_\phi \| p).
$$

Increasing $\beta$ makes it more expensive to carry information about a particular input. If every input maps to the prior, the penalty is zero and the code tells the decoder nothing about which image to reconstruct. This failure is called **posterior collapse**. Increasing $\beta$ alone gives no guarantee that separate coordinates will encode distinct physical quantities.

## The reparameterization trick

How can you differentiate through a random draw? Draw standard normal noise independently of the encoder, then shift and stretch it using the predicted parameters.

$$
\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

Hold one noise sample fixed during the backward pass. In a single coordinate, $\partial z/\partial\mu=1$ and $\partial z/\partial\sigma=\epsilon$. Backpropagation can now update both parameters from the reconstruction error. Draw fresh noise for the next sample.

## KL divergence term

For Gaussian encoder and standard normal prior, the KL divergence has a closed form:

$$
D_{\text{KL}}(q_\phi \| p) = -\frac{1}{2} \sum_{j=1}^{d} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right).
$$

Try one coordinate with $\mu=0$ and $\sigma=1$. The penalty vanishes. Moving the mean to 2 while keeping unit variance costs $2^2/2=2$ nats. Squeezing the variance toward zero makes $-\log\sigma^2$ diverge. Both the position and the width of the cloud matter.

## VAE model

```python
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 400)
        self.fc_mu = nn.Linear(400, 8)
        self.fc_logvar = nn.Linear(400, 8)
        self.fc3 = nn.Linear(8, 400)
        self.fc4 = nn.Linear(400, 784)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
```
<!--code-toggle-->
```pseudocode
CLASS VAE:
    INIT():
        fc1     = LINEAR(784, 400)
        fc_mu   = LINEAR(400, 8)
        fc_logvar = LINEAR(400, 8)
        fc3     = LINEAR(8, 400)
        fc4     = LINEAR(400, 784)

    ENCODE(x):
        h = RELU(fc1(x))
        RETURN fc_mu(h), fc_logvar(h)

    REPARAMETERIZE(mu, logvar):
        std = EXP(0.5 * logvar)
        eps = SAMPLE_NORMAL(shape=std.shape)
        RETURN mu + eps * std

    DECODE(z):
        h = RELU(fc3(z))
        RETURN SIGMOID(fc4(h))

    FORWARD(x):
        mu, logvar = ENCODE(FLATTEN(x))
        z = REPARAMETERIZE(mu, logvar)
        RETURN DECODE(z), mu, logvar
```

For binary pixels, the decoder outputs Bernoulli probabilities. Binary cross-entropy sums the negative log likelihood of the observed pixels for one sampled code. Add the exact Gaussian divergence to estimate the negative ELBO.

```python
def vae_loss(recon_x, x, mu, logvar):
    recon_loss = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss
```
<!--code-toggle-->
```pseudocode
FUNCTION vae_loss(recon_x, x, mu, logvar):
    recon_loss = BINARY_CROSS_ENTROPY(recon_x, FLATTEN(x), reduction="sum")
    kl_loss = -0.5 * SUM(1 + logvar - mu^2 - EXP(logvar))
    RETURN recon_loss + kl_loss
```

## The latent space

Turn on **Show 2D decoded grid**. Move the interpolation factor from 0.25 to 0.75. The sample crosses from $z_1=-1$ to $z_1=1$. Match its position to the same coordinates on the heatmap. Where would a small move change the decoded value most?

[[simulation adl-latent-interpolation]]

The grid uses a fixed smooth decoder with a single output. Smooth variation alone cannot tell you whether the intermediate codes resemble anything seen in training. For a detector model you could test the decoded images against a physical constraint, such as a known range of total deposited energy.

## Big Ideas

* A reconstruction test checks codes from the encoder. A generation test checks fresh draws from the prior.
* Minimizing the negative ELBO balances reconstruction against the cost of encoding information.
* Reparameterization separates a random draw from the learned shift and scale.

## What Comes Next

What if the output should preserve every boundary in an image? [U-Net Architecture](./unet) gives fine spatial details a direct route around the bottleneck.
