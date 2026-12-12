# Convolutional Neural Networks

Take a picture of a bright cross on a dark background. How would you tell a computer to find the edges without telling it where the cross is?

## Seeing edges by hand

A **kernel** is a small table of weights. Multiply each entry by the pixel underneath it and add the products. Slide the table one pixel and repeat. For the edge detector below, each output pixel is

$$
y=8\,I_{\rm center}-\sum_{\rm eight\ neighbors}I.
$$

On a uniform patch, the two terms cancel. On a bright pixel with four bright neighbors and four dark ones, the response is $8-4=4$ when bright means 1 and dark means 0.

Select **Cross** and **Edge Detection** on a $10\times10$ grid. Enable **Step-by-step mode** and set both output indices to 5 to check the prediction. Keep the row fixed and move the column to 2. Only two bright neighbors remain, so the response rises to 6.

[[simulation adl-convolution-demo]]

Now choose **Gradient**. Across the interior, opposite neighbors balance on a linear ramp. At the border, the filter sees zeros outside the image and can report an edge produced by the padding itself.

## Why convolutions?

Think about what happens as you slide the same filter across an image.

* Away from the edges, shifting the input by one pixel shifts the response by one pixel at stride one. This is **translation equivariance**.
* **Parameter sharing** lets you reuse the same nine weights at every position.
* **Locality** means each output depends on a small patch. Stacking layers lets you combine information from more distant pixels.

Ignoring biases, a dense map between two $28\times28$ arrays has $784^2=614{,}656$ weights. A single $3\times3$ filter on a single input channel has nine.

## The convolution operation

A filter takes an inner product with each local image patch. Deep learning libraries usually call this convolution, although the unflipped kernel gives cross-correlation.

$$
(I \star K)[i, j] = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} I[i + m, j + n] \cdot K[m, n].
$$

Key parameters:
* **Stride** $s$ is the step between patches. For input length $N$, padding $p$ on each side, kernel length $k$ and unit dilation, the output length is $\lfloor(N+2p-k)/s\rfloor+1$.
* **Padding** extends the input boundary. With stride one and an odd kernel, zero padding of $(k-1)/2$ on each side preserves length.
* **Dilation**: Inserting gaps between kernel elements to increase the receptive field without adding parameters.

## How a filter learns

A convolutional network learns the kernel entries by backpropagation. Since the same weight $K_{mn}$ appears in every patch, all those uses contribute to its gradient. For the unit-stride operation above,

$$
\frac{\partial L}{\partial K_{mn}}
=\sum_{i,j}\frac{\partial L}{\partial y_{ij}}I[i+m,j+n].
$$

*Each location votes on the same weight.* If the same edge helps at many locations, their contributions can reinforce each other. Later layers can combine several edges into corners or larger shapes.

Move **Illustrative epoch** from 0 to 100. Compare the signs on opposite sides of the horizontal and vertical filters. These weights interpolate toward fixed targets. In a trained model the task loss determines what emerges.

[[simulation adl-filter-evolution]]

## Pooling layers

**Pooling** summarizes a window of values. Moving a bright point within a max-pooling window may leave its output unchanged. Crossing into the next window can change two outputs at once.

* **Max pooling**: Takes the maximum in each window -- preserves the strongest feature in each region.
* **Average pooling**: Takes the mean. Smoother but may lose sharp features.
* **Global average pooling** (GAP): Averages each entire feature map to a single number. Replaces fully connected layers at the end of modern architectures, reducing parameters and overfitting.

## CNN model

```python
class ConvolutionalNetwork(nn.Module):
    def __init__(self, im_shape=(1, 28, 28), n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(in_features=8*7*7, out_features=32)
        self.fc2 = nn.Linear(in_features=32, out_features=10)

    def forward(self, x):
        x = F.relu(self.conv1(x))        # (1,28,28) -> (4,28,28)
        x = F.max_pool2d(x, 2, 2)        # (4,28,28) -> (4,14,14)
        x = F.relu(self.conv2(x))         # (4,14,14) -> (8,14,14)
        x = F.max_pool2d(x, 2, 2)         # (8,14,14) -> (8,7,7)
        x = x.view(-1, 8*7*7)            # flatten to (392,)
        x = F.relu(self.fc1(x))           # (392,) -> (32,)
        x = self.fc2(x)                   # (32,) -> (10,)
        return x
```
<!--code-toggle-->
```pseudocode
CLASS ConvolutionalNetwork:
    INIT(in_channels=1, n_classes=10):
        conv1 = CONV2D(1, 4, kernel=3, padding=1)
        conv2 = CONV2D(4, 8, kernel=3, padding=1)
        fc1   = LINEAR(8*7*7, 32)
        fc2   = LINEAR(32, 10)

    FORWARD(x):                        // Input: (1, 28, 28)
        x = RELU(conv1(x))            // -> (4, 28, 28)
        x = MAX_POOL_2D(x, size=2)    // -> (4, 14, 14)
        x = RELU(conv2(x))            // -> (8, 14, 14)
        x = MAX_POOL_2D(x, size=2)    // -> (8, 7, 7)
        x = FLATTEN(x)                // -> (392,)
        x = RELU(fc1(x))              // -> (32,)
        x = fc2(x)                    // -> (10,)
        RETURN x
```

## Receptive field

How much of a detector image can one output see? Its **receptive field** includes all input pixels that can affect it. At unit stride and dilation, the next $k$-wide filter combines $k$ overlapping neighborhoods. Their centers are one pixel apart, so the span grows by $k-1$ pixels along each axis.

$$
R_0=1,\qquad R_L=1+L(k-1).
$$

Try three $3\times3$ layers, then one $7\times7$ layer. Both cover a $7\times7$ region. With one channel throughout and no biases, the stack uses 27 weights and the single filter uses 49. Equal reach doesn't mean equal functions, especially if you add nonlinearities between the small filters.

[[simulation adl-receptive-field-growth]]

## Transfer learning

Training a CNN from scratch on a small dataset often overfits. **Transfer learning** leverages features learned on large datasets like ImageNet:

* **Feature extraction**: Freeze pre-trained convolutional layers, train only a new classification head.
* **Fine-tuning**: Unfreeze some or all layers, train with a small learning rate to adapt features while retaining general knowledge.

Check the transfer on held-out images from your own detector. A filter useful for natural photographs may need retraining when the resolution, noise or contrast changes.

## Big Ideas

* A shared kernel collects gradient contributions from every place it is used.
* Padding can introduce artificial boundaries, and downsampling can make a one-pixel shift matter.
* Receptive field measures which pixels can influence an output. The learned weights determine how much they actually do.

## What Comes Next

A convolutional classifier can recognize a pattern. Can a second network learn to generate patterns that the classifier accepts? [Generative Adversarial Networks](./gan) turns that question into a training rule.
