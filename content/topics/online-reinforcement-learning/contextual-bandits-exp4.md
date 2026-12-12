# Contextual Bandits and EXP4

Two detector settings work best under different conditions. You see the background light before each exposure, but you only find out how well the setting you picked worked. Should you compare your results with the best single setting, or with a rule that switches settings as the light changes?

A **contextual bandit** gets that clue before acting. An expert here is a fixed rule for turning the clue into a choice. The same expert can recommend different actions in different rounds.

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

## How one observation scores several experts

Suppose the context is 1. Four experts recommend, in order, always 0, always 1, match the context and invert it. With equal weights the votes split evenly. If you draw action 0 and lose one point, only the first and fourth experts recommended it. Both receive estimated loss $1/(1/2)=2$. Can an estimate really exceed the worst possible loss?

Yes. Half the time you would have drawn action 1 and assigned those same experts zero. Averaging the two possibilities gives their true loss of one. In general, holding the context, advice and losses fixed before the draw gives

$$
\mathbb E[\widehat L_{t,i}]
=\sum_a p_t(a)\frac{q_{t,i}(a)\ell_t(a)}{p_t(a)}
=\sum_a q_{t,i}(a)\ell_t(a).
$$

*The chance of observing an action cancels the factor that magnifies its loss.* Rare actions can give very noisy estimates. Uniform exploration keeps every sampling probability at least $\gamma/K$.

With losses in $[0,1]$ fixed in advance and suitable learning and exploration rates, expected regret against the best fixed expert in a finite class $\mathcal E$ is $O(\sqrt{KT\log|\mathcal E|})$.

## Reading the reward curves

In the simulation, matching the binary context earns one point. The matching expert earns $t$ points after $t$ rounds, so every flat step in the learner's reward curve adds exactly one to regret. Compare **Rounds** of 100 and 1,000. Divide final regret by the horizon to recover the fraction of missed matches. The demo retunes both rates when you change the horizon.

[[simulation contextual-bandit-exp4]]

## Big Ideas

* A fixed policy can adapt its actions to changing conditions.
* Correcting for partial feedback trades bias for variance. Lowering the probability of a choice makes its occasional losses count more.

## What Comes Next

Here the context changes independently of your actions. What if choosing a setting also drains the battery and changes tomorrow's options? [MDPs and Dynamic Programming](./mdp-and-dp) puts that effect into the model.

## Challenge

Dense advice costs $O(K|\mathcal E|)$ per round. How does the cost change if each expert recommends a single action? Which terms must still be computed to update the weights?
