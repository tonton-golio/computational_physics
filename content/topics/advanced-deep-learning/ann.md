# Artificial Neural Networks

A camera gives you 784 numbers for each handwritten digit. A classifier turns those numbers into ten scores. If it mistakes a 3 for an 8, how can one mistake tell you what to do with thousands of weights?

## A single neuron

A neuron applies an **activation function** to a biased, weighted sum.

$$
y = \sigma\!\left(\sum_{i=1}^{n} w_i x_i + b\right) = \sigma(\mathbf{w}^T \mathbf{x} + b).
$$

The weights $w_i$ determine how much each input contributes, the bias $b$ shifts the decision boundary, and $\sigma$ introduces nonlinearity.

## The perceptron

The simplest neural network is a single neuron called the **perceptron**. For binary classification it computes:

$$
\hat{y} = \begin{cases} 1 & \text{if } \mathbf{w}^T \mathbf{x} + b > 0, \\ 0 & \text{otherwise}. \end{cases}
$$

When it gets a prediction wrong, it adjusts its weights toward the mistake:

$$
\begin{aligned}
\mathbf{w} &\leftarrow \mathbf{w} + \eta (y - \hat{y})\,\mathbf{x}, \\
b &\leftarrow b+\eta(y-\hat y).
\end{aligned}
$$

This converges for linearly separable data but can't solve nonlinear problems like XOR. That limitation is what forced people to invent multilayer networks.

## Your first training loop

Flatten each image into 784 pixel values. A linear layer produces one score for each of the ten digits.

```pseudocode
train_data = LOAD_DATASET("MNIST", split="train")
APPLY_TRANSFORM(train_data, to_tensor)
train_loader = CREATE_DATALOADER(train_data, batch_size=100, shuffle=True)

model = SEQUENTIAL(FLATTEN, LINEAR(784, 10))
criterion = CROSS_ENTROPY_LOSS()
optimizer = ADAM(model.parameters(), lr=0.001)

FOR epoch = 1 TO 5:
    FOR EACH (batch_x, batch_y) IN train_loader:
        ZERO_GRADIENTS(optimizer)
        output = model(batch_x)
        loss = criterion(output, batch_y)
        BACKWARD(loss)
        UPDATE_PARAMETERS(optimizer)
    PRINT("Epoch", epoch, "Loss:", loss)
```

That single linear layer already gets about 92% accuracy on digit recognition. But it can only draw straight decision boundaries. To do better, we need nonlinearity and depth.

## Activation functions

Composing affine layers produces another affine map. A nonlinear activation between layers lets a network represent curved decision boundaries.

* **ReLU** returns $\max(0,x)$. Its derivative is zero for negative inputs, so a unit that stays negative receives no gradient through its activation.
* **Sigmoid** maps the real line to $(0,1)$. Its derivative peaks at $1/4$ and approaches zero in either tail.
* **Tanh** is centered at zero and also saturates for large input magnitudes.
* **Swish and GELU** are smooth alternatives that retain some response to negative inputs.

Compare the slopes near zero and in the tails. A small derivative reduces the gradient transmitted to the previous layer.

[[simulation adl-activation-functions]]

## Multilayer perceptrons

A **multilayer perceptron** stacks affine maps and activations. With a suitable activation and enough hidden units, a single hidden layer can approximate any continuous function on a compact domain to arbitrary accuracy. Depth can represent some functions with far fewer units by reusing intermediate features.

## Forward pass

The MLP processes input by passing it through each layer sequentially. Think of data flowing through a pipeline where each layer transforms the representation and extracts more abstract features. A two-hidden-layer MLP computes:

$$
\mathbf{h}_1 = \text{ReLU}(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \mathbf{h}_2 = \text{ReLU}(W_2 \mathbf{h}_1 + \mathbf{b}_2), \qquad \hat{\mathbf{y}} = \text{softmax}(W_3 \mathbf{h}_2 + \mathbf{b}_3).
$$

Dimensions change at each layer: $784 \to 120 \to 84 \to 10$. The final softmax converts logits into a probability distribution over 10 digit classes.

```pseudocode
CLASS MultilayerPerceptron:
    INIT(in_sz=784, out_sz=10, layers=[120, 84]):
        fc1 = LINEAR(in_sz, layers[0])
        fc2 = LINEAR(layers[0], layers[1])
        out = LINEAR(layers[1], out_sz)

    FORWARD(x):
        x = RELU(fc1(x))
        x = RELU(fc2(x))
        x = out(x)
        RETURN x
```

## Loss functions

How do we tell the network it messed up? We need a single number that measures how wrong the predictions are. That number is the **loss function**.

For one-hot labels, **cross-entropy loss** is $-\log p_y$, where $p_y$ is the probability assigned to the true class. Probabilities of 0.99 and 0.01 give losses of about 0.010 and 4.605 nats.

$$
\mathcal{L}_{\text{CE}} = -\sum_{c=1}^{C} y_c \log \hat{p}_c.
$$

**Mean squared error** is common in regression. Applied to sigmoid probabilities, its gradient with respect to the logit contains an extra factor $p(1-p)$ compared with binary cross-entropy, which slows correction of confident errors.

## Backpropagation

**Backpropagation** applies the chain rule in reverse through the computational graph.

For a single weight $w_{jk}^{(l)}$ in layer $l$:

$$
\frac{\partial \mathcal{L}}{\partial w_{jk}^{(l)}} = \delta_j^{(l)} \cdot h_k^{(l-1)},
$$

where the error signal $\delta$ propagates backward:

$$
\delta_j^{(l)} = \sigma'(a_j^{(l)}) \sum_i w_{ij}^{(l+1)} \delta_i^{(l+1)}.
$$

One-sided finite differences require a baseline evaluation and one additional forward pass per parameter. Reverse-mode differentiation computes the gradient of a scalar loss in one forward and one backward pass.

Work through one path in the smaller graph below. Suppose the hidden unit computes $h=\max(0,w_1x+b_1)$ and the output score is $s=w_2h+b_2$. With $x=2$, $w_1=1$, $b_1=0$ and $w_2=3$, the hidden unit is active. If the loss slope at the output is $-0.1$, the chain rule gives

$$
\frac{\partial L}{\partial w_1}
=(-0.1)\times3\times1\times2=-0.6.
$$

Choose **Backward Pass** and follow the path from the loss to the first weight. Where would the gradient vanish if you changed $b_1$ to $-3$? The hidden unit would see $2-3=-1$, where ReLU has zero slope.

[[simulation adl-backprop-flow]]

## The full training loop

Now let's put all the pieces together. Each training step does four things: forward pass, loss computation, backward pass, parameter update:

```pseudocode
model = MultilayerPerceptron()
criterion = CROSS_ENTROPY_LOSS()
optimizer = ADAM(model.parameters(), lr=0.001)

FOR epoch = 1 TO 10:
    FOR EACH (batch_x, batch_y) IN train_loader:
        ZERO_GRADIENTS(optimizer)
        output = model(FLATTEN(batch_x))
        loss = criterion(output, batch_y)
        BACKWARD(loss)
        UPDATE_PARAMETERS(optimizer)
```

Training iterates over the dataset in **epochs**, processing **mini-batches** at each step. When validation loss stops decreasing while training loss keeps falling, the model is overfitting -- time to stop training or add regularization.

## Big Ideas

* Without a nonlinear activation, composing affine layers gives another affine map.
* Backpropagation reuses intermediate derivatives across all parameters.
* A negative preactivation can cut off one gradient path even when the network makes a large error.

## What Comes Next

A gradient tells you the local slope. How far should you move along it? [Design and Optimization of Deep Learning](./design-and-optimization) compares update rules and learning rates.
