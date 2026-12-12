# Contextual Bandits and EXP4

## Context and partial feedback

A contextual bandit observes features before choosing an action and receives feedback only for that action. A recommendation system, for example, observes clicks only on displayed items.

## How EXP4 works

At round $t$, expert $i$ gives a distribution $q_{t,i}$ over $K$ actions for the observed context. Start with equal weights. Mix the weighted advice with uniform exploration at rate $\gamma>0$.

$$
p_t(a)=(1-\gamma)\frac{\sum_i w_{t,i}q_{t,i}(a)}{\sum_i w_{t,i}}+\frac{\gamma}{K}.
$$

Draw $A_t$ from $p_t$ and observe $\ell_t(A_t)$. The importance-weighted loss estimate for expert $i$ and the weight update are

$$
\widehat L_{t,i}=\frac{q_{t,i}(A_t)\ell_t(A_t)}{p_t(A_t)},\qquad
w_{t+1,i}=w_{t,i}\exp(-\eta\widehat L_{t,i}).
$$

Averaging over $A_t$ recovers the expert’s expected loss. For losses in $[0,1]$ fixed in advance and suitable learning and exploration rates, expected regret against the best fixed expert in a finite class $\mathcal E$ is $O(\sqrt{KT\log|\mathcal E|})$.

The example compares four policies. Two always choose the same action, one follows the binary context and one inverts it. Matching the context earns one point.

[[simulation contextual-bandit-exp4]]

## Challenge

Dense advice costs $O(K|\mathcal E|)$ per round. How does the cost change if each expert recommends a single action? Which terms must still be computed to update the weights?
