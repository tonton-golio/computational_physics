# Transformers and Attention Mechanisms

A detector shows a second flash long after the first. Is it an echo? A recurrent network has to carry information about the first flash through every intermediate step. **Self-attention** lets the later reading draw directly on the earlier one.

## The attention mechanism

Each **query** scores the available **keys**. A row-wise softmax converts those scores into weights for averaging the corresponding **values**.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V.
$$

For one query, suppose the scaled scores for two readings are $0$ and $\log 3$. Exponentiation gives 1 and 3. Dividing by their sum gives weights $1/4$ and $3/4$. If the values are 2 and 10, the output is $2/4+30/4=8$.

Why divide by $\sqrt{d_k}$? Imagine the query and key components are independent, with zero mean and variance one. The dot product sums $d_k$ independent products of variance one. Its standard deviation grows as $\sqrt{d_k}$. Dividing by that factor keeps the score spread comparable as you widen the head. Otherwise softmax can concentrate almost all the weight on one reading before training begins.

```pseudocode
FUNCTION scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = DIMENSION(Q, -1)
    scores = MATMUL(Q, TRANSPOSE(K)) / SQRT(d_k)
    IF mask IS NOT None:
        scores = FILL_WHERE(scores, mask == 0, -INF)
    weights = SOFTMAX(scores, dim=-1)
    RETURN MATMUL(weights, V)
```

## Which readings are allowed?

When predicting the next reading, seeing future measurements would give the model the answer. A **causal mask** replaces disallowed scores with negative infinity before softmax. Their exponentials vanish, and the remaining weights still sum to one.

Set **Token count** to 6 and move **Focus position** from 0 to 1. Read across the query row for *The*. Its only allowed key is itself, so that weight stays at one. Now follow *warm*, which can use all six keys. Compare the two rows again with three heads.

[[simulation adl-attention-heatmap]]

The demo uses preset peaks of different widths to isolate the effect of masking. A trained model derives scores from the tokens. A direct connection can carry very little information if the weight is tiny. Dense attention also needs a score for every pair of positions, so doubling sequence length quadruples the number of scores.

## Multi-head attention

**Multi-head attention** runs several attention functions in parallel. Each head learns its own projections for queries, keys and values. The model joins their outputs and mixes them with a learned matrix $W^O$.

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

**Positional encoding** supplies order information. Without positions or an order-dependent mask, self-attention is permutation equivariant. Permuting the input tokens permutes the corresponding outputs. One sinusoidal encoding is

$$
\text{PE}_{(pos, 2i)} = \sin(pos / 10000^{2i/d}), \qquad \text{PE}_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d}).
$$

## Transformer variants

**BERT** uses the encoder stack with masked language modeling -- randomly mask 15% of tokens and predict them from context. Bidirectional attention lets each token see both left and right.

**GPT** uses a decoder-only stack with causal self-attention. It predicts one token at a time from the available prefix, without a separate encoder for cross-attention.

**Vision Transformers** (ViT) split images into patches, embed each patch as a "word," and process them through a standard transformer encoder. They proved that CNN-style inductive biases aren't strictly necessary -- with enough data, transformers match or exceed CNN performance on images.

## Scaling laws and emergent abilities

Scaling laws describe empirical trends over measured ranges. Extrapolation depends on the training data, model family and compute budget.

## Big Ideas

* A row of attention weights describes how one query combines the available values.
* The mask sets which keys are available. The scores determine their relative influence.
* Short paths between distant readings come at the cost of a quadratic number of pairwise scores in dense attention.

## What Comes Next

A model with many heads can fit intricate patterns. Which ones carry over to new data? [Analysis and Theory of Deep Learning](./analysis-and-theory) asks why fitting the training set perfectly can lead to very different test errors.
