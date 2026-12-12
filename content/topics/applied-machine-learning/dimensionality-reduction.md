# Dimensionality Reduction

Two probes on a vibrating beam record nearly the same motion. One signal is the vibration they share. A much fainter signal is the tiny difference between them. Which one would you keep if you were looking for a twist in the beam?

## Principal component analysis

**Principal component analysis** (PCA) finds the direction with the largest variance, then the best remaining direction perpendicular to it, and so on. To see why, put each centered measurement in a row of $X$. Project the rows onto a unit vector $v$. The sample variance of those readings is $\|Xv\|^2/(n-1)=v^\top C v$.

For centered data matrix $X$:
$$
C=\frac{1}{n-1}X^\top X,\quad Z=X V_k
$$

Here $V_k$ contains the top $k$ eigenvectors of the covariance matrix $C$, and $Z$ is your data projected into $k$ dimensions. Each column of $V_k$ is a principal component -- a direction in feature space ranked by how much variance it explains.

For a unit vector written in the eigenvector basis, this variance is a weighted average of the eigenvalues. The weights are the squared coordinates of $v$ and sum to one. You get the largest possible variance by putting all the weight on the leading eigenvector.

Take two probes with unit variance and positive correlation $\rho$. The sum and difference directions have variances

$$
\mathrm{Var}\left(\frac{x_1\pm x_2}{\sqrt{2}}\right)=1\pm\rho.
$$

At $\rho=0.8$, the first direction captures $1.8/2=90\%$ of the total variance. Compare that prediction with **EVR1**, the sample estimate below. Change the sample count, then lower the correlation to 0.1. Why does the direction of the leading axis become harder to estimate when the two variances are close?

[[simulation aml-pca-correlated-data]]

With more probes, a **scree plot** shows how much each direction contributes. In this example the eigenvalues decrease exponentially. Set **Dimensions** to 8. Find the first point on the cumulative curve above 90%, then check by summing the corresponding bars.

[[simulation aml-explained-variance]]

## t-SNE: seeing your clusters

t-SNE fits a low-dimensional embedding by matching neighborhood probabilities.

Cluster area, density and distances between separated clusters can be misleading. Check whether neighborhoods persist across seeds and perplexities.

## UMAP

UMAP builds a weighted neighborhood graph and optimizes a low-dimensional layout to approximate its connectivity.

Roll a sheet of paper into a spiral. Two dots on adjacent turns can be close in space but far apart along the paper. A projection onto a plane can put them on top of each other.

Here color tracks the angle around the roll. Compare the color order in the three plots, then change **Neighbors** from 5 to 50. Which apparent gaps survive? A larger neighborhood can include points on another turn, creating a shortcut across the sheet.

[[simulation aml-tsne-umap-comparison]]

## Autoencoders and learned compression

Imagine a kid who has to describe a painting to a friend over the phone using only ten words. The friend tries to redraw the painting from those ten words alone. If the redrawing is good, those ten words captured the essence. The ten-word description is the **latent representation**, and the kid-and-friend pair is an **autoencoder**.

An autoencoder is a neural network trained to reconstruct its input through a narrow bottleneck. The encoder compresses the input to a low-dimensional code; the decoder reconstructs the original from that code.

$$
\mathbf{z}=f_\text{enc}(\mathbf{x}),\quad \hat{\mathbf{x}}=f_\text{dec}(\mathbf{z}),\quad \mathcal{L}=\|\mathbf{x}-\hat{\mathbf{x}}\|^2
$$

A small code that reconstructs held-out examples well is evidence for useful compression. The reconstruction tolerance matters. A beam with a weak twist might look perfectly reconstructed until you inspect the difference between the two probes.

## When to use which?

* **Speed and linear interpretability** -- PCA. Deterministic, fast, gives you explained-variance scores to decide how many dimensions to keep.
* **Detailed 2D cluster visualizations** -- t-SNE. Set perplexity carefully and run it multiple times with different seeds.
* **Fast nonlinear embedding that scales** -- UMAP. Handles large datasets well, often clearer global structure than t-SNE.
* **PCA underperforms, you need learnable nonlinear embedding** -- autoencoders. Especially valuable when you want to train the embedding end-to-end with a downstream model.

## So what did we really learn?

* A bend in the variance curve suggests a compression budget. A low-variance direction may still contain the entire signal you care about.
* Check a surprising cluster against the original measurements and vary the neighborhood size before giving it a physical interpretation.

## What Comes Next

How do you learn the nonlinear functions in an autoencoder? [Neural Network Fundamentals](./neural-networks-fundamentals) follows the error backward from a prediction to the weights.

## Check Your Understanding

1. What happens to the two probe variances as $\rho$ approaches one?
2. Could a single coordinate trace a curved trajectory that needs two principal components for accurate reconstruction?

## Challenge

Take a dataset with at least 10 features. Run PCA and plot the explained-variance curve to choose a candidate compression dimension using the training fold alone. Train a classifier on the full feature set and on the PCA-reduced set, and compare accuracy. At what number of retained components does performance stop improving? Now run t-SNE and UMAP on the same data. Which clusters appear in both layouts? Color the points by class. Where does a gap in the image suggest a class boundary that disappears when you check the labels?
