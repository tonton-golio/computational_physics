# MDPs and Dynamic Programming

Imagine steering a rover toward a sample site. Two moves offer the same immediate reward of zero. One takes you closer to the site, the other leaves you further away. How do you put a number on that difference?

In a **Markov decision process** (MDP), the current state and action determine the distribution of the next state and reward. If battery charge affects which moves work, position alone is an incomplete state.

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

Split the discounted sum into the first reward and everything that follows, $G_t=r_t+\gamma G_{t+1}$. After the first move you can make the best choice from wherever you land. Average that future value over possible landing sites, then choose the best first action.

$$
V^*(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\right].
$$

Call the right-hand side applied to a candidate value function $V$ the **Bellman update** $BV$. Suppose two guesses differ by at most $\epsilon$ in every state. Averaging over landing sites cannot enlarge that gap. Discounting shrinks it to at most $\gamma\epsilon$, and taking the maximum over the same actions preserves that bound.

For bounded rewards in a finite MDP with $0\le\gamma<1$, the Bellman optimality operator is a contraction in the maximum norm with factor $\gamma$. It has a unique fixed point $V^*$.

Discounting weights a reward $t$ steps ahead by $\gamma^t$. Undiscounted returns can be finite in terminating tasks. In continuing tasks the sum can diverge, and average reward is a separate objective.

## A grid you can solve by hand

Give the goal a fixed terminal value of 1, with zero reward on the moves themselves. Each step discounts the remaining value by $\gamma=e^{-0.45}$. A cell $d$ moves away along a shortest path is therefore worth $\gamma^d$.

Compare the cells at row 5, column 3 and row 4, column 4. Both are two moves from the goal and have value $e^{-0.9}\approx0.41$. Trace the ten moves from the opposite corner. How many different shortest paths could replace the one shown?

[[simulation gridworld-mdp]]

## Dynamic programming

Given the transition probabilities and expected rewards, compute values by repeated Bellman updates.

**Value iteration** repeatedly applies the Bellman optimality operator, combining evaluation and improvement into one step. Start with any guess, keep sweeping, and converge to $V^*$.

**Policy iteration** alternates exact policy evaluation and greedy improvement. In a finite discounted MDP, keeping the current action on ties ensures that each policy change improves at least one state. Only finitely many deterministic policies exist.

**Policy evaluation** computes $V^\pi$ for a fixed policy by iterating the Bellman backup, or by solving the linear system $V^\pi = r^\pi + \gamma P^\pi V^\pi$ directly for small problems.

In value iteration, the **Bellman residual** is the largest change one more update would make, $\|BV-V\|_\infty$. The contraction argument above gives a useful stopping rule. If the change is at most $\epsilon$, all remaining changes sum to at most $\epsilon/(1-\gamma)$.

Compare that continuous measure with the number of policy changes in the illustrative curves below. Increase **Iterations** from 10 to 40. Can the best action be clear even while its value is still changing?

[[simulation dp-convergence]]

## Comparing policies by simulation

Imagine a queue of orders. Each period you can pay a setup cost $K$ to clear a nonempty queue or wait and pay $c$ per outstanding order. With backlog $b$, processing is cheaper *this period* if $K<bc$. Waiting, though, might let you clear several new orders for the same setup cost next time.

Keep the cost per unfilled order fixed and increase the setup cost from 0.5 to 2. Watch where the average cost reaches its minimum. The demo compares policies that process a nonempty queue with a fixed probability. Its marker picks the cheapest sampled probability over repeated trials. A policy that can see the backlog could choose differently at each queue length.

[[simulation mdp-simulation]]

## Big Ideas

* A Bellman update separates the immediate reward from the value of the state you reach.
* With discounting, a small residual bounds the remaining value error. The bound weakens as $\gamma$ approaches one.

## What Comes Next

What if the transition probabilities are unknown but you can run repeated trials? [Monte Carlo Methods for RL](./monte-carlo-rl) estimates values from completed episodes.
