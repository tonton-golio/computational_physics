# Neural Network Fundamentals

Imagine trying to estimate a particle's energy from two sensor readings. A straight line works at low energies, but one sensor starts saturating. How can a model learn to change its slope when it reaches that bend?

## The multilayer perceptron

A feedforward network (MLP) with $L$ layers computes:

$$
\mathbf{h}^{(l)}=\sigma\bigl(W^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)}\bigr),\quad l=1,\ldots,L
$$

Each layer takes the previous layer's output, applies a linear transformation (multiply by weights $W$, add bias $b$), then passes the result through a nonlinear activation function $\sigma$. The input is $\mathbf{h}^{(0)}=\mathbf{x}$, and the final layer produces predictions -- logits for classification, continuous values for regression.

Why does stacking layers help? Each layer composes a new set of features from the previous ones. The first layer might detect edges; the second, shapes; the third, objects. Depth lets the network build increasingly abstract representations.

## Activation functions

Without a nonlinear activation, stacking layers would be pointless -- a chain of linear transformations is just one big linear transformation. The activation function is what gives neural networks their power.

**ReLU** returns $\max(0,x)$. Its slope is 1 on the positive side and 0 on the negative side. If the input stays negative for every training example, the unit receives no gradient through this activation.

**Leaky ReLU** ($\max(\alpha x, x)$ with small $\alpha>0$) fixes dead neurons by giving a small slope to negative inputs.

**Sigmoid** ($1/(1+e^{-x})$) squashes output to $(0,1)$, natural for probabilities. But for large $|x|$, the gradient nearly vanishes, making deep networks hard to train.

**Tanh** is a zero-centered sigmoid with the same vanishing gradient issue.

**GELU / SiLU** are smooth approximations to ReLU used in transformers. Slightly better training dynamics in practice.

Start with ReLU for hidden layers unless you have a specific reason to choose otherwise.

[[figure aml-activation-gallery]]

Compare **ReLU** with **Leaky ReLU** in the derivative plot at $x=-2$. The first has slope zero, while the second passes through 10% of an incoming gradient in this example. Now compare **Sigmoid** with **Tanh** near zero.

[[simulation aml-activation-gallery]]

## Backpropagation by hand

Follow one hidden unit with preactivation $z=w_1x_1+w_2x_2+b$, output $h=\max(0,z)$ and outgoing weight $v$. Let the final prediction $\hat y$ be the sum of all the weighted hidden outputs plus a bias. For a target of one and loss $L=(\hat y-1)^2/2$, the chain rule gives

$$
\frac{\partial L}{\partial w_1}
=(\hat y-1)\,v\,\mathbf 1_{\{z>0\}}\,x_1.
$$

Read the factors from left to right. How far off is the output? How strongly does it depend on this hidden unit? Is that unit active? How much does its input change when you adjust the weight? We've taken the ReLU derivative at zero to be zero.

[[figure aml-numeric-forward-backward]]

Set both inputs below to zero. The hidden biases are $0.1,-0.1,0.2$, so the hidden outputs are $0.1,0,0.2$. With outgoing weights $0.7,-0.5,0.4$ and bias $0.1$, the prediction is $0.07+0+0.08+0.1=0.25$. Check the half squared error of $0.28125$ against the rounded readout. Press **Backward**. Which incoming weights have zero derivative even though the loss is positive?

[[simulation aml-forward-backward-pass]]

Across many layers these local factors multiply. Toggle the two hidden activations from ReLU to sigmoid below. Compare how much signal reaches the input. This model uses representative slopes to illustrate the product. A real network also multiplies by learned weight matrices.

[[simulation aml-backprop-blame]]

Stopping a gradient at a layer's output cuts the path to earlier layers. Freezing the layer's weights alone still allows differentiation with respect to its input.

## Regularization

Neural networks have many parameters, and given enough capacity they will happily memorize the training data -- including the noise. Regularization fights this.

**Dropout** randomly zeroes out a fraction of activations during training, forcing the network to learn redundant representations. It acts as an implicit ensemble: each training step uses a different random sub-network.

An **quadratic penalty** adds $\lambda\|\theta\|_2^2$ to the loss. With plain gradient descent this shrinks the weights at every step.

**Batch normalization** normalizes activations within each mini-batch to zero mean and unit variance, stabilizing training and allowing higher learning rates.

**Early stopping** monitors validation loss and halts training when it starts increasing. Often the most effective regularizer -- your model is telling you it has learned all the real patterns.

## Universal approximation

With a suitable activation and enough hidden units, a single hidden layer can approximate any continuous function on a compact domain to arbitrary accuracy. Think of adding more bends to a piecewise linear fit. Each new ReLU can place a bend at another point. The theorem leaves open how many units you'll need and whether training will find the right weights.

## So what did we really learn?

* A hidden unit can introduce a bend in a prediction curve. A stack of affine layers alone cannot.
* Backpropagation multiplies local sensitivities. One zero factor can silence a whole path.
* For some functions, reusing intermediate features lets a deep network do the same work with fewer units.

## What Comes Next

If your inputs describe atoms and bonds, how do you keep a prediction consistent when someone renumbers the atoms? [Graph Neural Networks](./graph-neural-networks) shares a single update rule across a whole molecule.

## Check Your Understanding

1. With both inputs zero, can the output bias still receive a gradient?
2. How could a ReLU unit that is inactive for one example still learn during a batch update?

## Challenge

Build a two-layer MLP by hand (on paper or in a few lines of NumPy) and train it on the XOR problem -- four input points, four labels, no library. Derive the backpropagation updates yourself using the chain rule, implement gradient descent by hand, and verify that the network converges. What is the minimum number of hidden neurons required? What happens if you use a linear activation instead of ReLU? Can you prove, not just observe, why the linear version fails?
