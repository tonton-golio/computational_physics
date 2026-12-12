# Artificial Neural Networks

## A single neuron

A neuron takes a weighted sum of its inputs, adds a bias and applies an **activation function**.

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
\mathbf{w} \leftarrow \mathbf{w} + \eta \, (y - \hat{y}) \, \mathbf{x}.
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
        RETURN LOG_SOFTMAX(x, dim=1)
```

## Loss functions

How do we tell the network it messed up? We need a single number that measures how wrong the predictions are. That number is the **loss function**.

**Cross-entropy loss** is the standard for classification. The intuition is beautiful: if the model is 99% confident in the right answer, the loss is tiny ($-\log 0.99 \approx 0.01$). If it's only 1% confident, the loss is enormous ($-\log 0.01 \approx 4.6$). Cross-entropy *punishes confident wrong answers severely*:

$$
\mathcal{L}_{\text{CE}} = -\sum_{c=1}^{C} y_c \log \hat{p}_c.
$$

**Mean squared error** is used for regression. It's not ideal for classification because its gradients become very small when the prediction is confident but wrong -- exactly when you need the strongest learning signal.

## Backpropagation

Here's the trick that made everything possible. Imagine the error is a hot potato passed backward through a chain of friends. Each friend only needs to know how much to adjust their own throw. That's **backpropagation** -- the chain rule applied systematically through the computational graph.

For a single weight $w_{jk}^{(l)}$ in layer $l$:

$$
\frac{\partial \mathcal{L}}{\partial w_{jk}^{(l)}} = \delta_j^{(l)} \cdot h_k^{(l-1)},
$$

where the error signal $\delta$ propagates backward:

$$
\delta_j^{(l)} = \sigma'(a_j^{(l)}) \sum_i w_{ij}^{(l+1)} \delta_i^{(l+1)}.
$$

Why is this such a big deal? Without backprop, training a million-parameter network would require roughly a million separate forward passes per update -- just to estimate each gradient by wiggling one weight at a time. Backprop does the same job with **one** forward pass and **one** backward pass. It's the difference between "possible in theory" and "runs on my laptop tonight."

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

* Without nonlinearity, a million-layer network is still just a straight line -- activations are what make depth matter.
* Backprop is the chain rule applied cleverly: one backward pass computes every gradient simultaneously.
* The universal approximation theorem promises width is enough, but depth is what makes fitting *efficient*.

## What Comes Next

You now have a network that can learn, but you've left enormous questions on the table: what learning rate should you use? How do you stop the network from memorizing noise? How do you find good hyperparameters in a space with hundreds of dimensions? The next lesson takes on the optimizer and the full toolkit of regularization, schedules, and initialization strategies that separate a network that trains from one that generalizes.
