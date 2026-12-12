# Gene Regulatory Networks

A regulatory network connects genes through activation and repression. Small recurring groups of connections are called **motifs**.

## Types of regulation

The sign of a direct interaction describes the local response.

* **Positive**: $A \rightarrow B$. More A means more B.
* **Negative**: $A \dashv B$. More A means less B.

## The multiplication rule

Given a closed loop, assign $+1$ to each activation arrow and $-1$ to each repression arrow, then multiply around the loop:

$$
A \rightarrow B \rightarrow C \dashv A
$$

gives $(+1)(+1)(-1)=-1$, so a small increase in $A$ returns as a decrease. This is negative feedback. An even number of repressions gives positive feedback. The sign tells you the direction of the returning change. Whether it grows or dies away depends on its size and timing.

## Recurring motifs

### Negative autoregulation

A decreasing production rate opposes a rise in concentration. In a one-variable system, the [slope at the crossing](./feedback-loops) tells you how quickly a small deviation dies away.

### Positive autoregulation

An increasing production rate reinforces a rise in concentration. If production rises faster than loss near one crossing, that crossing is unstable. The same equations can have stable states on either side.

### The feed-forward loop

A signal $X$ affects $Z$ by two paths, directly and through an intermediate $Y$. If the paths have the same sign, the loop is **coherent**. When the output requires both inputs, the slow buildup of $Y$ can delay the response and attenuate brief signals.

If the paths have opposite signs, the loop is **incoherent**. A fast positive response followed by slower inhibition can give a pulse even when the input stays high.

### The toggle switch

$$
U \dashv V, \qquad V \dashv U.
$$

Two negative links give positive feedback. Under suitable conditions a high value of $U$ keeps $V$ low, which in turn allows $U$ to stay high. A second stable state can have the roles reversed.

In the gallery compare **PF** with **FFL**. The first shows two paths with different starting values. The second shows three variables along the same path. Follow the input signal, the intermediate and the output in turn. Which responds first when the signal rises?

[[simulation motif-gallery]]

## Simplifying the equations

When mRNA dynamics are much faster than protein, we can write a single equation for protein. For positive feedback:

$$
\frac{\mathrm{d}P}{\mathrm{d}t} = \frac{\beta \, (P/K)^n}{1 + (P/K)^n} - \gamma \, P,
$$

where $\beta$ absorbs transcription and translation rates. For negative regulation:

$$
\frac{\mathrm{d}P}{\mathrm{d}t} = \frac{\beta}{1 + (P/K)^n} - \gamma \, P.
$$

> *Not cheating -- just separation of timescales. mRNA adjusts so quickly it effectively slaves to the protein level.*

## Graphical analysis

The plots below show the normalized production functions before subtracting the loss term. At $P=K$, both curves equal $1/2$ for every Hill coefficient $H$. Compare $H=1$ and $H=4$. What changes near the midpoint?

[[simulation hill-function]]

To locate the steady states, imagine adding the straight line $\gamma P/\beta$ to each graph. At $K=1$ and $\gamma/\beta=1/2$, the line passes through the common midpoint. For activation the slope there is $H/(4K)$. Increasing $H$ from 1 to 4 takes that slope from 0.25 to 1. The crossing stays put while its stability changes.

## Big Ideas

* The sign of a loop and the stability of an equilibrium answer different questions.
* Following the intermediate variable can explain why a response is delayed.
* An equilibrium can change stability even when its location stays fixed.

## What Comes Next

[Bacterial growth](./bacterial-growth) adds a resource constraint to these dynamic models. Several processes now share a finite budget.

## Check Your Understanding

1. What sign does $A\dashv B\dashv C\rightarrow A$ have? What information is missing if you want to predict a trajectory?
2. Why can a coherent feed-forward loop attenuate a brief signal? What if either input is sufficient?
3. For the activation curve above, at what $H$ does the slope test at the midpoint become inconclusive?

## Challenge

For the toggle switch with $\dot{U} = \alpha_1/(1+V^n) - U$ and $\dot{V} = \alpha_2/(1+U^n) - V$ ($\alpha_1 = \alpha_2 = 5$, $n = 2$), find the nullclines by setting each derivative to zero. Plot them in the $(U,V)$ plane. Where do they cross? Why does mutual repression create two stable states and one unstable saddle?
