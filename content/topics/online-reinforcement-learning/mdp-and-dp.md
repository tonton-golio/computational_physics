# MDPs and Dynamic Programming

## State transitions

In a Markov decision process, each action affects both the immediate reward and the distribution of the next state.

## The MDP tuple

An MDP is five things:

$$
\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle
$$

$\mathcal S$ and $\mathcal A$ are the state and action spaces. $P(s^\prime\mid s,a)$ gives the transition probability and $R$ specifies rewards. Write $r_t$ for the reward on the transition from $s_t$ to $s_{t+1}$ and $r(s,a)$ for its conditional mean. The discount factor is $\gamma$.

A **policy** $\pi$ tells you what to do in each state. The goal: find the policy that maximizes cumulative discounted reward.

## Value functions: scoring a policy

How good is a policy? We measure it with value functions. The state-value function $V^\pi(s)$ tells you the expected total discounted reward starting in state $s$ and following $\pi$ forever:

$$
V^\pi(s)=\mathbb{E}^\pi\left[\sum_{t=0}^{\infty}\gamma^t r_t \mid s_0=s\right].
$$

The action-value function $Q^\pi(s,a)$ tells you the same thing, but conditioned on taking action $a$ first:

$$
Q^\pi(s,a)=\mathbb{E}^\pi\left[\sum_{t=0}^{\infty}\gamma^t r_t \mid s_0=s,a_0=a\right].
$$

## The Bellman equation

The optimal value satisfies the Bellman optimality equation.

$$
V^*(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\right].
$$

For bounded rewards in a finite MDP with $0\le\gamma<1$, the Bellman optimality operator is a contraction in the maximum norm with factor $\gamma$. It has a unique fixed point $V^*$.

Discounting weights a reward $t$ steps ahead by $\gamma^t$. Undiscounted returns can be finite in terminating tasks. In continuing tasks the sum can diverge, and average reward is a separate objective.

## Dynamic programming

Given the transition probabilities and expected rewards, compute values by repeated Bellman updates.

**Value iteration** repeatedly applies the Bellman optimality operator, combining evaluation and improvement into one step. Start with any guess, keep sweeping, and converge to $V^*$.

**Policy iteration** alternates exact policy evaluation and greedy improvement. In a finite discounted MDP, keeping the current action on ties ensures that each policy change improves at least one state. Only finitely many deterministic policies exist.

**Policy evaluation** computes $V^\pi$ for a fixed policy by iterating the Bellman backup, or by solving the linear system $V^\pi = r^\pi + \gamma P^\pi V^\pi$ directly for small problems.

These updates require the reward and transition model.

[[simulation gridworld-mdp]]
[[simulation dp-convergence]]
[[simulation mdp-simulation]]

## Challenge

Design a small MDP (5 states, 2 actions) where policy iteration converges in exactly 2 improvement steps but value iteration requires many sweeps to reach the same accuracy. Compute the exact optimal policy and the number of value-iteration sweeps needed to get within $\epsilon = 0.01$ of $V^*$ in the $\ell^\infty$ norm. What does this reveal about the relationship between policy and value convergence rates?
