# Recurrent Neural Networks (Extension)

A sensor records a sudden kick to a pendulum. Ten readings later, how much of that kick still influences your prediction? A **recurrent neural network** (RNN) carries a hidden state from one reading to the next.

## Core recurrence

A standard feedforward network processes each input independently, with no memory. An RNN adds a crucial ingredient: a hidden state $h_t$ that carries information from one timestep to the next.

At each timestep $t$:
$$
h_t=f(W_{xh}x_t + W_{hh}h_{t-1} + b_h),\quad
y_t=g(W_{hy}h_t+b_y)
$$

The hidden state $h_t$ is a blend of the current input $x_t$ and the previous hidden state $h_{t-1}$, passed through a nonlinearity. The same weights are reused at every timestep -- the network "unrolls" through time but shares parameters. This means an RNN can, in principle, handle sequences of any length, reading one token at a time and carrying a compressed summary of everything it has seen.

## The vanishing gradient problem

Freeze the later inputs and nudge an earlier state. In the scalar model $h_t=a h_{t-1}+x_t$, the nudge gets multiplied by $a$ at each step. The chain rule gives

$$
\frac{\partial L}{\partial h_{t-k}}
=\frac{\partial L}{\partial h_t}\,a^k
$$

for a loss $L$ that depends only on the final state $h_t$. With $a=0.7$, just $0.7^{10}\approx0.028$ of the final gradient reaches ten steps back. With $a=1.3$ the factor is nearly 14.

For a nonlinear recurrence the multiplier changes. Each step contributes a matrix $\mathrm{diag}(f'(z_t))W_{hh}$, where $z_t$ is the input to the activation. Saturated activations can shrink gradients even with large weights. Gradient clipping limits unusually large updates.

## Gated variants: LSTM and GRU

A **long short-term memory** (LSTM) network keeps a separate cell state. For one coordinate the update is

$$
c_t=f_t c_{t-1}+i_t\tilde c_t.
$$

The forget gate $f_t$ sets how much survives, and the input gate $i_t$ sets how much of the candidate $\tilde c_t$ to write. An output gate controls how much of the cell is visible. Along the direct path through the cell, each step multiplies a perturbation by $f_t$. The network can learn to keep that factor near one while waiting for the next important event.

Set **Highlight word** to 0. Count ten positions to the right in the default sentence. At **RNN decay** 0.70, compare the predicted 0.03 with the LSTM row, where $0.97^{10}\approx0.74$. Now raise the decay setting to 0.95. How much of the gap remains?

[[simulation aml-rnn-memory-highway]]

The display models decay with distance on both sides of the highlighted word. A forward recurrence carries information only to later positions. In a trained LSTM, the gate can change with every input.

A **gated recurrent unit** (GRU) combines storage and output in one hidden state. An update gate mixes the old state and a candidate, while a reset gate controls how the candidate uses the past.

## So what did we really learn?

* Memory depends on a product of local sensitivities. Even a small loss per step compounds over time.
* A learned gate can preserve a signal across quiet intervals and replace it when fresh evidence arrives.

## What Comes Next

So far we've used data to predict a target. Can you learn to produce new data with the same statistics? [Generative Adversarial Networks](./generative-adversarial-networks) turns that question into a game between two models.

## Check Your Understanding

1. If a scalar recurrence has $a=-0.9$, what happens to the sign and size of a perturbation?
2. How many steps does it take a constant forget gate of 0.97 to halve a signal?

## Challenge

Design an experiment to isolate how much long-range context an LSTM actually uses. Construct synthetic sequences where the correct prediction at the last position depends on a token at position 1, with 50 irrelevant tokens in between. Train an LSTM and a baseline that can only see the last 5 tokens. Compare accuracy, then vary the gap length and plot how LSTM accuracy degrades. At what gap length does the LSTM stop beating the short-context baseline? What does that tell you about the effective memory horizon of a trained LSTM?
