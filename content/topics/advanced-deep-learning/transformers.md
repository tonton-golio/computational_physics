# Transformers and Attention Mechanisms

## Why attention?

A recurrent network passes information through successive states. Self-attention connects distant tokens in a single layer.

## The attention mechanism

Each **query** scores the available **keys**. A row-wise softmax converts those scores into weights for averaging the corresponding **values**.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V.
$$

The scaling factor $\sqrt{d_k}$ prevents dot products from growing too large, which would push softmax into saturated regions with tiny gradients.

Each row of attention weights sums to one.

```pseudocode
FUNCTION scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = DIMENSION(Q, -1)
    scores = MATMUL(Q, TRANSPOSE(K)) / SQRT(d_k)
    IF mask IS NOT None:
        scores = FILL_WHERE(scores, mask == 0, -INF)
    weights = SOFTMAX(scores, dim=-1)
    RETURN MATMUL(weights, V)
```

## What if we didn't have attention?

Without attention, a recurrent network passes information from word 1 to word 100 through 99 sequential steps. Long-range dependencies become almost impossible to learn. Attention gives every word a direct phone line to every other word -- no intermediaries, no signal loss. And because all the lookups happen in parallel, it's also vastly faster to compute.

## Multi-head attention

A single attention function captures one type of relationship at a time. But language is rich -- words relate syntactically, semantically, positionally, and logically. **Multi-head attention** runs several attention functions in parallel, each looking for a different pattern:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O.
$$

One head might attend to adjacent words. Another focuses on long-range syntax. Another tracks coreference. The network learns which relationships are useful.

## The transformer architecture

The **transformer** replaces recurrence entirely with attention. It changed everything -- modern language models, vision transformers, protein structure prediction.

**Encoder block** (repeated $N$ times):
1. Multi-head self-attention.
2. Add & layer normalization.
3. Position-wise feedforward network.
4. Add & layer normalization.

**Decoder block** (repeated $N$ times):
1. Masked multi-head self-attention (causal mask prevents attending to future tokens -- no cheating).
2. Multi-head cross-attention (attends to encoder output).
3. Position-wise feedforward network.
4. Add & layer normalization at each step.

**Positional encoding** injects sequence order since attention is permutation-invariant. Without it, "dog bites man" and "man bites dog" would look identical:

$$
\text{PE}_{(pos, 2i)} = \sin(pos / 10000^{2i/d}), \qquad \text{PE}_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d}).
$$

[[simulation adl-attention-heatmap]]

## The architecture zoo (briefly)

**BERT** uses the encoder stack with masked language modeling -- randomly mask 15% of tokens and predict them from context. Bidirectional attention lets each token see both left and right.

**GPT** uses the decoder stack with causal attention -- predict the next word given all previous words. Autoregressive generation, scaled to enormous size.

**Vision Transformers** (ViT) split images into patches, embed each patch as a "word," and process them through a standard transformer encoder. They proved that CNN-style inductive biases aren't strictly necessary -- with enough data, transformers match or exceed CNN performance on images.

## Scaling laws and emergent abilities

Wait till you see this. Double the size, double the data, and the machine suddenly invents arithmetic it never saw before. Loss scales as a power law in model parameters, dataset size, and compute -- predictably, boringly, like clockwork. But then certain capabilities (chain-of-thought reasoning, translation) appear only above a threshold model size. Small models can't do them at all; large models suddenly can. That's still one of the most startling things anyone has watched.

## Beyond transformers

* **Diffusion models** have surpassed GANs for image generation by iteratively denoising random noise.
* **State space models** (Mamba, S4) offer linear scaling in sequence length, showing strong performance where the quadratic cost of attention becomes prohibitive.

## Key results

* Attention replaces the sequential telephone chain with a direct connection between every pair of positions -- constant-depth path between any two tokens, regardless of distance.
* The query-key-value abstraction is a soft database lookup: retrieve a weighted blend of all records, where the weights are learned from context.
* Positional encodings are a confession that attention is permutation-invariant -- without them, word order vanishes entirely.
